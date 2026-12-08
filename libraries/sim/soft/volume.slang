#include "sim/soft/iso_constraint.slang"
// Rows of Dm^-1 are the rest gradients of the last three tet shape functions.
// Tet colours share the particle position and inverse mass columns with cloth.
// The multipliers have one row per tet for each of the two scalar energies.
void soft_project_tet(uint k, float h, float dampingTime, bool volume) {
    uint4 id = tet_load(k);
    float3 x0 = p_load(id.x);
    float3 e1 = p_load(id.y) - x0;
    float3 e2 = p_load(id.z) - x0;
    float3 e3 = p_load(id.w) - x0;
    float3 b1 = tet_grad1_load(k), b2 = tet_grad2_load(k), b3 = tet_grad3_load(k);
    float3 f0 = e1*b1.x + e2*b2.x + e3*b3.x;
    float3 f1 = e1*b1.y + e2*b2.y + e3*b3.y;
    float3 f2 = e1*b1.z + e2*b2.z + e3*b3.z;
    float3 c0 = cross(f1,f2), c1 = cross(f2,f0), c2 = cross(f0,f1);
    float j = dot(f0,c0);
    bool recover = j < 0.2;
    if (!isfinite(j)) { attempt_error_atomic_max(0, k+1); return; }
    float constraint = recover ? j-0.2 : j-1;
    float3 g0 = c0, g1 = c1, g2 = c2;
    float2 compliance = tet_compliance_load(k);
    float2 lambda = tet_lambda_load(k);
    float alpha = (volume ? compliance.x : compliance.y)/(h*h);
    if (!volume && recover) return;
    if (!volume) {
        // Wdev = G V0 (J^(-2/3) tr(F^T F) - 3)/2.
        float3 d,e;
        constraint=soft_iso_constraint(f0,f1,f2,j,d,e);
        if (constraint == 0) return;
        // dW/dF is proportional to F^-T (F^T F - tr(F^T F)/3 I).
        float factor=pow(j,-2.0/3.0)/(j*constraint);
        g0=(c0*d.x+c1*e.x+c2*e.y)*factor;
        g1=(c0*e.x+c1*d.y+c2*e.z)*factor;
        g2=(c0*e.y+c1*e.z+c2*d.z)*factor;
    }
    float3 d1=g0*b1.x+g1*b1.y+g2*b1.z;
    float3 d2=g0*b2.x+g1*b2.y+g2*b2.z;
    float3 d3=g0*b3.x+g1*b3.y+g2*b3.z;
    float3 d0=-d1-d2-d3;
    float4 w=float4(mass_load(id.x),mass_load(id.y),mass_load(id.z),mass_load(id.w));
    float inverseMass=dot(w,float4(dot(d0,d0),dot(d1,d1),dot(d2,d2),dot(d3,d3)));
    if (recover) {
        float3 b0=-b1-b2-b3;
        float4 restNorm2=float4(dot(b0,b0),dot(b1,b1),dot(b2,b2),dot(b3,b3));
        // Compare with the denominator at rest, in the same mass and length units.
        float restMass=dot(w,restNorm2);
        if (!isfinite(inverseMass) || !(inverseMass>1.e-7*restMass)) { attempt_error_atomic_max(0,k+1); return; }
        float dl=-constraint/inverseMass;
        float3 gradients[4]={d0,d1,d2,d3};
        // Limit each displacement to the smallest rest altitude. Check all
        // four before writing so a rejected attempt leaves no partial shift.
        float maxRestNorm2=max(max(restNorm2.x,restNorm2.y),max(restNorm2.z,restNorm2.w));
        float3 shifts[4];
        for(uint i=0;i<4;++i) {
            shifts[i]=w[i]*gradients[i]*dl;
            if (!(dot(shifts[i],shifts[i])*maxRestNorm2 <= 1)) {
                attempt_error_atomic_max(0,k+1);
                return;
            }
        }
        moving_atomic_max(0,1);
        for(uint i=0;i<4;++i) {
            float3 shift=shifts[i];
            p_store(id[i],p_load(id[i])+shift);
            split_shift_store(id[i],split_shift_load(id[i])+shift);
        }
        return;
    }
    float oldConstraint = constraint;
    if (dampingTime > 0) {
        float3 origin = old_load(id.x);
        float3 a = old_load(id.y)-origin, b = old_load(id.z)-origin, c = old_load(id.w)-origin;
        float3 u = a*b1.x+b*b2.x+c*b3.x;
        float3 v = a*b1.y+b*b2.y+c*b3.y;
        float3 w0 = a*b1.z+b*b2.z+c*b3.z;
        float oldJ = dot(u,cross(v,w0));
        if (!(oldJ > 0)) { attempt_error_atomic_max(0,k+1); return; }
        float3 oldD,oldE;
        oldConstraint = volume ? oldJ-1 : soft_iso_constraint(u,v,w0,oldJ,oldD,oldE);
    }
    // PhysX passes its imported volume coefficient straight to a Kelvin-Voigt
    // term. For stress proportional to C + tau*dC/dt, gamma = tau/h.
    float dl = soft_damped_multiplier(constraint, constraint-oldConstraint,
        volume ? lambda.x : lambda.y, alpha, inverseMass, dampingTime/h);
    float3 v0=w.x*d0*dl,v1=w.y*d1*dl,v2=w.z*d2*dl,v3=w.w*d3*dl;
    // Bound the spectral norm of the relative update by its Frobenius norm.
    // If ||delta Ds Ds^-1|| < 1, Ds + t delta Ds is nonsingular for all t in [0,1].
    float det=dot(e1,cross(e2,e3));
    float3 r1=cross(e2,e3)/det,r2=cross(e3,e1)/det,r3=cross(e1,e2)/det;
    float3 a=v1-v0,b=v2-v0,c=v3-v0;
    float3 h0=a*r1.x+b*r2.x+c*r3.x,h1=a*r1.y+b*r2.y+c*r3.y,h2=a*r1.z+b*r2.z+c*r3.z;
    float bound=sqrt(dot(h0,h0)+dot(h1,h1)+dot(h2,h2));
    if (!isfinite(bound)) { attempt_error_atomic_max(0,k+1); return; }
    float fraction=bound>0.9 ? 0.9/bound : 1.0;
    // The damped XPBD residual produces this relative deformation update.
    // Below one float epsilon it is beneath the precision of the shape solve.
    if (bound > 1.1920929e-7) moving_atomic_max(0,1);
    if (volume) lambda.x+=fraction*dl; else lambda.y+=fraction*dl;
    tet_lambda_store(k,lambda);
    p_store(id.x,x0+fraction*v0);
    p_store(id.y,p_load(id.y)+fraction*v1);
    p_store(id.z,p_load(id.z)+fraction*v2);
    p_store(id.w,p_load(id.w)+fraction*v3);
}
