import vork_constants;
import vork_prelude;

public interface IReceiverHemisphereGrid {
    static uint2 extent();
    static float4 load_ao(int2 q);
    static float4 load_cell_receiver(int2 q);
    static float3 load_indirect(int2 q);
}

public float4 receiver_hemisphere<G : IReceiverHemisphereGrid>(
    Frame frame,
    int2 p,
    float3 position,
    float3 n,
    bool match_object,
    uint receiver_key,
) {
    let coord=(float2(p)+.5)/frame.ao.w-.5;let base=int2(floor(coord));
    let view_depth=-(mul(float4(position,1.),frame.view)).z;
    let thickness=max(REG_AO_FILTER_MIN_THICKNESS,view_depth*REG_AO_FILTER_DEPTH_SCALE);
    let key_mask=ao_receiver_key(match_object ? ~0u : 0u,frame.flags.w>0.);
    let required_key=receiver_key & key_mask;
    let extent=int2(G.extent());
    var sum=0.;var weights=0.;var incident=float3(0.);
    for(var y=1-REG_AO_UPSAMPLE_RADIUS;y<=REG_AO_UPSAMPLE_RADIUS;y++) {for(var x=1-REG_AO_UPSAMPLE_RADIUS;x<=REG_AO_UPSAMPLE_RADIUS;x++) {
        let q=clamp(base+int2(x,y),int2(0),extent-1);
        let tap=G.load_ao(q);if (tap.y<=0.) {continue;}
        let site=G.load_cell_receiver(q);
        if((asuint(site.w) & key_mask)!=required_key) {continue;}
        let other=site.xyz;
        let other_normal=decode_octahedron(tap.zw);
        let dz=dot(other-position,n)/thickness;
        let spatial=max(float2(0.),float2(1.)-abs(float2(base+int2(x,y))-coord)/float(REG_AO_UPSAMPLE_RADIUS));
        let weight=spatial.x*spatial.y*exp(-dz*dz)*pow(max(dot(n,other_normal),0.),REG_AO_BLUR_NORMAL_POWER);
        sum+=tap.x*weight;weights+=weight;
        if (frame.flags.w>0.) {incident+=G.load_indirect(q)*weight;}
    }}
    if (weights<=REG_POSITIVE_EPSILON) {
        let center=int2(round(coord));
        var best_distance=0.;
        var donor=int2(-1);
        let max_ring=4*REG_AO_UPSAMPLE_RADIUS;
        for(var ring=0;ring<=max_ring;ring++) {
            for(var row=0;row<=2*max_ring;row++) {
                if(row>2*ring) {break;}
                let dy=row-ring;
                // Visit each perimeter cell once, in row order.
                let full_row=abs(dy)==ring;
                let cells=full_row ? 2*ring+1 : 2;
                for(var cell=0;cell<=2*max_ring;cell++) {
                    if(cell>=cells) {break;}
                    let dx=full_row ? cell-ring : (cell==0 ? -ring : ring);
                    let q=center+int2(dx,dy);
                    if(any(q<0) || any(q>=extent)) {continue;}
                    let site=G.load_cell_receiver(q);
                    if((asuint(site.w) & key_mask)!=required_key) {continue;}
                    let tap=G.load_ao(q);
                    if(tap.y<=0.) {continue;}
                    let delta=site.xyz-position;
                    let donor_normal=decode_octahedron(tap.zw);
                    if(dot(n,donor_normal)<0.9 || abs(dot(delta,n))>thickness ||
                       abs(dot(delta,donor_normal))>thickness) {continue;}
                    let distance=dot(delta,delta);
                    if(donor.x<0 || distance<best_distance) {best_distance=distance;donor=q;}
                }
            }
            if(donor.x>=0) {
                var radiance=float3(0.);
                if(frame.flags.w>0.) {radiance=G.load_indirect(donor);}
                return float4(radiance,G.load_ao(donor).x);
            }
        }
        return float4(0.,0.,0.,1.);
    }
    return float4(incident/weights,sum/weights);
}
