// Separate the trace of the Gram matrix from its deviator before taking a
// difference of energies. A uniform stretch has exactly zero shear energy.
float soft_iso_constraint(float3 f0, float3 f1, float3 f2, float j,
                          out float3 diagonal, out float3 offDiagonal) {
    float a=dot(f0,f0), b=dot(f1,f1), c=dot(f2,f2);
    float mean=(a+b+c)/3;
    diagonal=float3((a-b)+(a-c),(b-a)+(b-c),(c-a)+(c-b))/3;
    offDiagonal=float3(dot(f0,f1),dot(f0,f2),dot(f1,f2));
    float3 d=diagonal/mean, e=offDiagonal/mean;
    // D = F^T F/mean - I is traceless. det(I+D) = 1-u.
    float detD=d.x*d.y*d.z+2*e.x*e.y*e.z
        -d.x*e.z*e.z-d.y*e.y*e.y-d.z*e.x*e.x;
    float u=0.5*dot(d,d)+dot(e,e)-detD;
    if (u<0.25) {
        float r=pow(1-u,1.0/3.0);
        return sqrt(max(0.0,3*u/(r*(1+r+r*r))));
    }
    return sqrt(max(0.0,pow(j,-2.0/3.0)*(a+b+c)-3));
}
