// Lat-long radiance proposal, uniform in solid angle within each selected cell.
// The actual float CDF increments define its PDF, including zero-mass cells.
import vork_constants;
import vork_prelude;
// Allocate fewer full-sphere draws when most diffuse sky energy faces away.
float diffuse_environment_probability(float3 front,float3 back,float3 tint) {
    let luma=tint*REG_LUMINANCE;
    let receiver=max(dot(front,luma),0.);
    let opposite=max(dot(back,luma),0.);
    return clamp(receiver/max(receiver+opposite,1e-30),.05,.5);
}
// Packed u32 buffer layout for a W x H proposal:
//   [0 .. W*H):                 asuint(float) global CDF
//   [W*H .. W*H + H):           asuint(float) contiguous marginal row CDF (4 KB for H=1024, L1-resident)
//   [W*H + H .. +256):          packed marginal row quantile bounds (lo | (hi << 16)) for 256 u.y buckets
//   [W*H + H + 256 .. +H*32):   per-row conditional column quantile bounds (64 u16s = 32 u32s per row, L2-resident)
static const uint ENV_MARGINAL_BUCKETS = 256u;
static const uint ENV_ROW_BUCKETS = 64u;
static const uint ENV_ROW_QUANTILE_WORDS = 32u;

float environment_proposal_pdf(StructuredBuffer<uint> distribution,uint2 size,float3 direction) {
    if (size.x<=1u && size.y<=1u) {return 1./(4.*REG_PI);}
    let uv=equirect_uv(direction);
    let cell=min(uint2(float2(frac(uv.x),clamp(uv.y,0.,1.))*float2(size)),size-1u);
    let index=cell.y*size.x+cell.x;
    let previous=index>0u ? asfloat(distribution[index-1u]) : 0.;
    let mass=asfloat(distribution[index])-previous;
    let angle=REG_PI/float(size.y);
    let solid_angle=REG_TAU/float(size.x)*2.*sin(angle*(float(cell.y)+.5))*sin(.5*angle);
    return mass/solid_angle;
}
// The first of `count` entries first, first+stride, ... whose cumulative value,
// relative to `base`, exceeds `target`: zero-mass entries are never chosen.
uint environment_cdf_search(StructuredBuffer<uint> distribution,uint first,uint stride,uint count,float base,float target) {
    var low=0u;var high=count-1u;
    // Each comparison at least halves the remaining interval (rounded up).
    // A nonempty u32-sized table therefore needs at most 32 comparisons.
    for(uint comparisons=0u; comparisons<REG_U32_SEARCH_STEPS && low<high; comparisons++) {
        let mid=low+(high-low)/2u;
        if (asfloat(distribution[first+mid*stride])-base<=target) {low=mid+1u;} else {high=mid;}
    }
    return low;
}
uint environment_cdf_search_range(StructuredBuffer<uint> distribution,uint first,uint low,uint high,float base,float target) {
    for(uint comparisons=0u; comparisons<REG_U32_SEARCH_STEPS && low<high; comparisons++) {
        let mid=low+(high-low)/2u;
        if (asfloat(distribution[first+mid])-base<=target) {low=mid+1u;} else {high=mid;}
    }
    return low;
}
// Inverts the marginal row CDF with u.y, then the row's conditional column CDF
// with u.x, as Cycles does: 2D-stratified points stay stratified across cells.
// Quantile bounds narrow both binary searches without changing the selected cell.
float3 environment_proposal_sample(StructuredBuffer<uint> distribution,uint2 size,float2 u, out float pdf) {
    if (size.x<=1u && size.y<=1u) {
        let phi=REG_TAU*(u.x-.5);
        let cosine=1.-2.*u.y;
        let sine=sqrt(max(1.-cosine*cosine,0.));
        pdf=1./(4.*REG_PI);
        return float3(sine*cos(phi),cosine,sine*sin(phi));
    }
    let cells=size.x*size.y;
    let marginal_offset=cells;
    let marginal_q_offset=cells+size.y;
    let row_q_offset=marginal_q_offset+ENV_MARGINAL_BUCKETS;

    let row_bucket=min(uint(max(u.y,0.)*float(ENV_MARGINAL_BUCKETS)),ENV_MARGINAL_BUCKETS-1u);
    let row_bounds=distribution[marginal_q_offset+row_bucket];
    let row=environment_cdf_search_range(distribution,marginal_offset,row_bounds&0xffffu,row_bounds>>16u,0.,u.y);
    let row_start=row>0u ? asfloat(distribution[marginal_offset+row-1u]) : 0.;
    let row_mass=asfloat(distribution[marginal_offset+row])-row_start;
    // Relative to the row start: adding u.x*row_mass to a large global prefix
    // would round away the conditional coordinate. Below the row's mass, so
    // rounding never lands on trailing empty cells.
    let target=min(u.x*row_mass,screen_next_float(row_mass,false));
    let col_bucket=min(uint(max(u.x,0.)*float(ENV_ROW_BUCKETS)),ENV_ROW_BUCKETS-1u);
    let row_q_base=row_q_offset+row*ENV_ROW_QUANTILE_WORDS;
    let q_word0=distribution[row_q_base+(col_bucket>>1u)];
    let col_lo=((col_bucket&1u)==0u) ? (q_word0&0xffffu) : (q_word0>>16u);
    uint col_hi;
    if (col_bucket==ENV_ROW_BUCKETS-1u) {col_hi=size.x-1u;}
    else if ((col_bucket&1u)==0u) {col_hi=q_word0>>16u;}
    else {col_hi=distribution[row_q_base+(col_bucket>>1u)+1u]&0xffffu;}
    let column=environment_cdf_search_range(distribution,row*size.x,col_lo,col_hi,row_start,target);

    let at=row*size.x+column;
    let prev_raw=at>0u ? asfloat(distribution[at-1u]) : 0.;
    let curr_raw=asfloat(distribution[at]);
    let previous=prev_raw-row_start;
    let fraction=(target-previous)/(curr_raw-row_start-previous);
    let height=(u.y-row_start)/row_mass;
    let phi=REG_TAU*((float(column)+fraction)/float(size.x)-.5);
    let angle=REG_PI/float(size.y);
    let cosine=lerp(cos(angle*float(row)),cos(angle*float(row+1u)),height);
    let sine=sqrt(max(1.-cosine*cosine,0.));
    let solid_angle=REG_TAU/float(size.x)*2.*sin(angle*(float(row)+.5))*sin(.5*angle);
    pdf=(curr_raw-prev_raw)/solid_angle;
    return float3(sine*cos(phi),cosine,sine*sin(phi));
}
