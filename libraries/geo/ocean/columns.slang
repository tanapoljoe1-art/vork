struct Inputs { uint n; };
void compute(ComputeContext ctx, Inputs p) {
    uint lane=ctx.id.x%64, line=ctx.id.x/64;
    for (uint z=lane; z<p.n; z+=64) row[reversed(z,p.n)]=partial_load(line*p.n+z);
    transform(lane,p.n);
    for (uint z=lane; z<p.n; z+=64) displacement_store(line*p.n+z,row[z].x);
}
