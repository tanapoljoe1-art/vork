// Solve each contact patch in stable feature order. Fixed and animated bodies
// supply prescribed velocities to every dynamic island they touch.
struct Inputs { uint pair_capacity; uint iterations; uint iteration_limit; float tolerance; uint max_rows = 0;
#ifdef RIGID_JOINTS
    uint joint_colors; uint measure_load;
#endif
};

groupshared float laneChange[64];

groupshared uint impactLanes[64];
#ifdef RIGID_JOINTS
float4 conjugateJoint(float4 q) { return float4(-q.xyz, q.w); }
float4 composeJoint(float4 a, float4 b) {
    return float4(a.w*b.xyz + b.w*a.xyz + cross(a.xyz,b.xyz), a.w*b.w-dot(a.xyz,b.xyz));
}
float3 jointVector(float4 q, float3 v) {
    float3 t=2.*cross(q.xyz,v);
    return v+q.w*t+cross(q.xyz,t);
}

// Bilateral rows use an unrestricted impulse. A limit imposes only its
// closing-speed bound and a slack coordinate transmits no reaction.
float jointTarget(float x, float freeSpeed, float lo, float hi, float h, bool physical) {
    float lower=(lo-x)/h, upper=(hi-x)/h;
    if (physical) { lower=min(lower,0.); upper=max(upper,0.); }
    return clamp(freeSpeed,lower,upper);
}

void jointLinear(inout Body a, inout Body b, float3 ra, float3 rb, float3 n, float target,
                 inout float3 total) {
    float speed=dot(n,b.v+cross(b.w,rb)-a.v-cross(a.w,ra));
    float k=dot(n,response(a,ra,n)+response(b,rb,n));
    if (k<=0.) return;
    float3 impulse=n*((target-speed)/k);
    applyImpulse(a,ra,-impulse);
    applyImpulse(b,rb,impulse);
    total+=impulse;
}

void jointAngular(inout Body a, inout Body b, float3 n, float target, inout float3 total) {
    float k=dot(n,inverseInertia(a,n)+inverseInertia(b,n));
    if (k<=0.) return;
    float3 impulse=n*((target-dot(n,b.w-a.w))/k);
    a.w-=inverseInertia(a,impulse);
    b.w+=inverseInertia(b,impulse);
    total+=impulse;
}

void jointLinearLimit(inout Body a, inout Body b, float3 ra, float3 rb, float3 n,
                      float coord, float lo, float hi, float h, float correction, bool physical,
                      inout float3 total) {
    if (lo == hi) {
        jointLinear(a, b, ra, rb, n, correction * (coord - lo), total);
        return;
    }
    float v = dot(n, b.v + cross(b.w, rb) - a.v - cross(a.w, ra));
    float k = dot(n, response(a, ra, n) + response(b, rb, n));
    if (!(k > 1e-30) || !finiteScalar(k)) return;
    float freeSpeed = v - k * dot(n, total);
    float target = jointTarget(coord, freeSpeed, lo, hi, h, physical);
    float dLam = (target - v) / k;
    if (!finiteScalar(dLam)) return;
    float3 imp = n * dLam;
    applyImpulse(a, ra, -imp);
    applyImpulse(b, rb, imp);
    total += imp;
}

void jointAngularLimit(inout Body a, inout Body b, float3 n,
                       float coord, float lo, float hi, float h, float correction, bool physical,
                       inout float oldLam, inout float3 total) {
    if (lo == hi) {
        float k = dot(n, inverseInertia(a, n) + inverseInertia(b, n));
        if (!(k > 1e-30) || !finiteScalar(k)) return;
        float dLam = (correction * (coord - lo) - dot(n, b.w - a.w)) / k;
        if (!finiteScalar(dLam)) return;
        float3 imp = n * dLam;
        a.w -= inverseInertia(a, imp);
        b.w += inverseInertia(b, imp);
        oldLam += dLam;
        total += imp;
        return;
    }
    float v = dot(n, b.w - a.w);
    float k = dot(n, inverseInertia(a, n) + inverseInertia(b, n));
    if (!(k > 1e-30) || !finiteScalar(k)) return;
    float freeSpeed = v - k * oldLam;
    float target = jointTarget(coord, freeSpeed, lo, hi, h, physical);
    float dLam = (target - v) / k;
    if (!finiteScalar(dLam)) return;
    float3 imp = n * dLam;
    a.w -= inverseInertia(a, imp);
    b.w += inverseInertia(b, imp);
    oldLam += dLam;
    total += imp;
}

void jointLinearSpringRow(inout Body a, inout Body b, float3 ra, float3 rb, float3 n,
                          float coord, float4 sp, float dt, inout float oldLam) {
    float denomSC = dt * sp.x + sp.y;
    if (!(denomSC > 0.) || !finiteScalar(denomSC)) return;
    float v = dot(n, b.v + cross(b.w, rb) - a.v - cross(a.w, ra));
    float k = dot(n, response(a, ra, n) + response(b, rb, n));
    if (!(k > 1e-30) || !finiteScalar(k)) return;
    float gamma = 1. / (dt * denomSC);
    float beta = (dt * sp.x) / denomSC;
    float e = coord - sp.z;
    float dLam = (-(beta / dt) * e - v - gamma * oldLam) / (k + gamma);
    if (!finiteScalar(dLam)) return;
    float3 imp = n * dLam;
    applyImpulse(a, ra, -imp);
    applyImpulse(b, rb, imp);
    oldLam += dLam;
}

void jointAngularSpringRow(inout Body a, inout Body b, float3 n,
                           float coord, float4 sp, float dt, inout float oldLam) {
    float denomSC = dt * sp.x + sp.y;
    if (!(denomSC > 0.) || !finiteScalar(denomSC)) return;
    float v = dot(n, b.w - a.w);
    float k = dot(n, inverseInertia(a, n) + inverseInertia(b, n));
    if (!(k > 1e-30) || !finiteScalar(k)) return;
    float gamma = 1. / (dt * denomSC);
    float beta = (dt * sp.x) / denomSC;
    float e = coord - sp.z;
    float dLam = (-(beta / dt) * e - v - gamma * oldLam) / (k + gamma);
    if (!finiteScalar(dLam)) return;
    float3 imp = n * dLam;
    a.w -= inverseInertia(a, imp);
    b.w += inverseInertia(b, imp);
    oldLam += dLam;
}

// Bullet btGeneric6DofSpring2Constraint (zlib) Euler XYZ decomposition and axes.
void jointEulerXYZ(float4 fb, float3 x, float3 y, float3 z,
                   out float3 angles, out float3 a0, out float3 a1, out float3 a2) {
    float3 bx = jointVector(fb, float3(1, 0, 0));
    float3 by = jointVector(fb, float3(0, 1, 0));
    float3 bz = cross(bx, by);
    float r02 = dot(x, bz);
    float ry = asin(clamp(r02, -1., 1.));
    float rx, rz;
    if (abs(r02) < 0.99999) {
        rx = atan2(-dot(y, bz), dot(z, bz));
        rz = atan2(-dot(x, by), dot(x, bx));
    } else {
        rx = atan2(dot(z, by), dot(y, by));
        rz = 0.;
    }
    angles = float3(rx, ry, rz);
    a0 = x;
    a1 = cos(rx) * y + sin(rx) * z;
    a2 = bz;
}

float3 decoupleEuler(float3 torque, float3 a0, float3 a1, float3 a2) {
    float ty = dot(a1, torque);
    float s02 = dot(a0, a2);
    float den = 1. - s02 * s02;
    float d0 = dot(a0, torque), d2 = dot(a2, torque);
    float tx = den > 1e-4 ? (d0 - s02 * d2) / den : d0;
    float tz = den > 1e-4 ? (d2 - s02 * d0) / den : 0.;
    return float3(tx, ty, tz);
}

bool clampGlueDelta(float3 base, inout float3 total, float limit, out float3 excess) {
    excess=float3(0.);
    if (limit>=3.4028234e38) return false;
    float3 d=total-base;
    float m=max(abs(d.x),max(abs(d.y),abs(d.z)));
    if (!(m>0.) || !all(isfinite(d))) return false;
    float cap=max(limit*0.010*1.001,1.1754944e-38);
    // Normalize by max component m so length(u) stays in [1, sqrt(3)] without fp32 overflow.
    float3 u=d/m;
    float lenU=length(u);
    if (m<=cap/lenU) return false;
    float3 next=base+u*(cap/lenU);
    excess=total-next;
    total=next;
    return true;
}

float solveJoint(uint j, uint root, float dt, bool start, bool reset, bool physical, bool saveReaction, bool saveSupport, bool control, bool impactPhase) {
    uint ia=joint_endpoint_load(2*j), ib=joint_endpoint_load(2*j+1);
    if (joint_broken_load(j)!=0) return 0.;
    bool world=ib==0xffffffff;
    PairPose pose=(PairPose)0; pose.collider=0xffffffff; pose.horizon=dt;
    if (!world) {
        pose=samplePairPose(ia,ib,dt);
        if (pose.horizon<local_left_load(ia)) pin_horizon_atomic_min(root,asuint(pose.horizon));
    }
    Body a=readBody(pose,ia);
    Body b=(Body)0;
    float4 qa=pairRotation(pose,ia), qb=float4(0.,0.,0.,1.);
    if (!world) { b=readBody(pose,ib); qb=pairRotation(pose,ib); }
    float3 va0=a.v, vb0=b.v, wa0=a.w, wb0=b.w;
    float3 ra=jointVector(qa,joint_translation_load(2*j));
    float3 rb=jointVector(qb,joint_translation_load(2*j+1));
    float3 delta=(b.centre-a.centre)+(rb-ra);
    float4 fa=composeJoint(qa,joint_rotation_load(2*j));
    float4 fb=composeJoint(qb,joint_rotation_load(2*j+1));
    float3 x=jointVector(fa,float3(1,0,0)), y=jointVector(fa,float3(0,1,0)), z=cross(x,y);
    float h=max(min(local_left_load(ia),pose.horizon),1e-8);
    float correction=physical ? 0. : -0.2/dt;
    uint kind=joint_kind_load(j);
    uint flags=joint_flags_load(j);
    float4 limits=joint_limits_load(j);
    // A zero-radius sphere constrains the full anchor translation.
    if (kind==4 && limits.y==0.) kind=2;
    float3 force=reset ? float3(0.) : joint_iter_linear_load(j);
    float3 torque=reset ? float3(0.) : joint_iter_angular_load(j);
    float3 springLin=reset ? float3(0.) : joint_spring_linear_load(j);
    float3 springAng=reset ? float3(0.) : joint_spring_angular_load(j);
    if (kind==1) ra+=x*dot(delta,x);
    else if (kind==6u || kind==7u || kind==8u || kind==9u) ra+=delta;
    if (start) {
        // Start from the last accepted solve. A component replay starts from
        // the tick snapshot. Zero-time refinement already has the impulses
        // in its velocities and never enters this branch.
        bool tickStart=local_sweeps_load(ia)==0 || local_reset_load(ia)==1;
        force=tickStart ? previous_joint_reaction_load(j) : joint_reaction_load(j);
        torque=tickStart ? previous_joint_couple_load(j) : joint_couple_load(j);
        springLin=float3(0.);
        springAng=float3(0.);
        if (kind==2 || kind==4) torque=float3(0.);
        if (kind==4 || kind==1 || kind==0) {
            float dist=length(delta);
            float3 axis=kind==4 && dist>1e-8 ? delta/dist : x;
            float coord=kind==4 ? dist : dot(x,delta);
            if (kind==0) {
                float4 rel=composeJoint(conjugateJoint(fa),fb);
                float p=2.*atan2(rel.x,rel.w);
                coord=p+6.28318530718*round((joint_angle_load(j)-p)/6.28318530718);
            }
            float impulse=dot(kind==0 ? torque : force,axis);
            bool active=limits.x==limits.y || (impulse>0. && coord<=limits.x) || (impulse<0. && coord>=limits.y);
            if (kind==4) force=active ? axis*impulse : float3(0.);
            else if (!active && kind==1) force-=axis*impulse;
            else if (!active) torque-=axis*impulse;
        } else if (kind==6u) {
            float fx=dot(force,x), cx=dot(delta,x);
            float2 l0=joint_dof_limits_load(6u*j+0u);
            bool actLin=(flags & 0x200u)!=0u && (l0.x==l0.y || (fx>0. && cx<=l0.x) || (fx<0. && cx>=l0.y));
            if (!actLin) force-=x*fx;
            float4 rel=composeJoint(conjugateJoint(fa),fb);
            float p=2.*atan2(rel.x,rel.w);
            float ang=p+6.28318530718*round((joint_angle_load(j)-p)/6.28318530718);
            float tx=dot(torque,x);
            float2 a0=joint_dof_limits_load(6u*j+3u);
            bool actAng=(flags & 0x1000u)!=0u && (a0.x==a0.y || (tx>0. && ang<=a0.x) || (tx<0. && ang>=a0.y));
            if (!actAng) torque-=x*tx;
        } else if (kind==7u || kind==8u) {
            float3 ax[3] = { x, y, z };
            float3 newF = float3(0.);
            for (uint k=0u; k<3u; ++k) {
                if ((flags & (1u << (9u+k))) == 0u) continue;
                float2 lim = joint_dof_limits_load(6u*j+k);
                float c = dot(delta, ax[k]);
                float imp = dot(force, ax[k]);
                bool act = lim.x == lim.y || (imp > 0. && c <= lim.x) || (imp < 0. && c >= lim.y);
                if (act) newF += ax[k] * imp;
            }
            force = newF;
            uint angMode = (flags >> 17u) & 7u;
            if (angMode == 1u) {
                // All 3 angular axes locked at [0, 0]: keep full torque warm start.
            } else if (angMode >= 2u && angMode <= 4u) {
                uint u = angMode - 2u;
                float3 ua = ax[u];
                float4 rel = composeJoint(conjugateJoint(fa), fb);
                float comp = u==0u ? rel.x : (u==1u ? rel.y : rel.z);
                float p = 2. * atan2(comp, rel.w);
                float ang = p + 6.28318530718 * round((joint_angle_load(j) - p) / 6.28318530718);
                float tu = dot(torque, ua);
                float2 lim = joint_dof_limits_load(6u*j+3u+u);
                bool act = (flags & (1u << (12u+u))) != 0u &&
                    (lim.x == lim.y || (tu > 0. && ang <= lim.x) || (tu < 0. && ang >= lim.y));
                if (!act) torque -= ua * tu;
            } else {
                float3 angs, ea0, ea1, ea2;
                jointEulerXYZ(fb, x, y, z, angs, ea0, ea1, ea2);
                float3 eAx[3] = { ea0, ea1, ea2 };
                float3 dec = decoupleEuler(torque, ea0, ea1, ea2);
                float3 newT = float3(0.);
                for (uint k=0u; k<3u; ++k) {
                    if ((flags & (1u << (12u+k))) == 0u) continue;
                    float2 lim = joint_dof_limits_load(6u*j+3u+k);
                    float c = k==0u ? angs.x : (k==1u ? angs.y : angs.z);
                    float imp = k==0u ? dec.x : (k==1u ? dec.y : dec.z);
                    bool act = lim.x == lim.y || (imp > 0. && c <= lim.x) || (imp < 0. && c >= lim.y);
                    if (act) newT += eAx[k] * imp;
                }
                torque = newT;
            }
        } else if (kind==9u) {
            float hMotor = tickStart ? dt : h;
            if ((flags & 0x80u) != 0u) {
                float2 mp = joint_dof_limits_load(6u*j+0u);
                float maxImp = mp.y < 3.4e38 ? mp.y * hMotor : 3.4e38;
                force = x * clamp(dot(force, x), -maxImp, maxImp);
            } else force = float3(0.);
            if ((flags & 0x100u) != 0u) {
                float2 mp = joint_dof_limits_load(6u*j+3u);
                float maxImp = mp.y < 3.4e38 ? mp.y * hMotor : 3.4e38;
                torque = x * clamp(dot(torque, x), -maxImp, maxImp);
            } else torque = float3(0.);
        } else if (kind==10u) {
            // Keep locked 3D pivot force; clear unilateral cone-twist torque warm start.
            torque = float3(0.);
        }
        applyImpulse(a,ra,-force); applyImpulse(b,rb,force);
        a.w-=inverseInertia(a,torque); b.w+=inverseInertia(b,torque);
        writeBody(ia,a); if (!world) writeBody(ib,b);
        joint_iter_linear_store(j,force); joint_iter_angular_store(j,torque);
        joint_spring_linear_store(j,springLin); joint_spring_angular_store(j,springAng);
        joint_reaction_store(j,force); joint_couple_store(j,torque);
        return 0.;
    }
    float3 worldSpringF = float3(0.);
    float3 worldSpringM = float3(0.);
    if (kind==4) {
        float lengthNow=length(delta);
        float3 n=lengthNow>1e-8 ? delta/lengthNow : x;
        float3 relative=b.v+cross(b.w,rb)-a.v-cross(a.w,ra);
        float v=dot(n,relative);
        float freeSpeed=v-dot(n,response(a,ra,n)+response(b,rb,n))*dot(n,force);
        // Cast the relative anchor trajectory against each limit sphere.
        // Slack transmits no impulse until the component reaches a boundary.
        float speed2=dot(relative,relative), along=dot(delta,relative);
        // advance_pose uses a constant world angular velocity during each
        // accepted interval. The deviation of a rotating point from its
        // initial tangent is bounded by |w x (w x r)| t^2 / 2.
        float acceleration=length(cross(a.w,cross(a.w,ra)))+length(cross(b.w,cross(b.w,rb)));
        float target=freeSpeed;
        for (uint side=0; side<2; ++side) {
            float radius=side==0 ? limits.x : limits.y;
            if (side==0 && radius==0.) continue;
            float gap=(lengthNow-radius);
            float shell=acceleration>0. ? 8.*1.1920929e-7*max(lengthNow,radius) : 0.;
            if (side==0 ? gap<=shell : gap>=-shell) {
                float bound=physical ? 0. : -gap/h;
                target=side==0 ? max(target,bound) : min(target,bound);
            } else if (acceleration>0.) {
                // Certify the entire tangent segment, including its closest
                // approach for an inner limit. This predicate is monotone
                // as the segment and its enclosing error radius grow.
                float lo=0., hi=h;
                for (uint i=0; i<24; ++i) {
                    float t=i==0 ? hi : .5*(lo+hi);
                    float nearest=speed2>0. ? clamp(-along/speed2,0.,t) : 0.;
                    float error=.5*acceleration*t*t;
                    bool safe=side==0 ? length(delta+relative*nearest)-error>radius :
                        max(lengthNow,length(delta+relative*t))+error<radius;
                    if (safe) { lo=t; if (i==0) break; }
                    else hi=t;
                }
                if (!control && lo<h) pin_horizon_atomic_min(root,asuint(lo));
            } else if (speed2>0.) {
                float c=gap*(lengthNow+radius);
                float discriminant=along*along-speed2*c;
                if (discriminant<=0.) continue;
                float radial=side==0 ? -sqrt(discriminant) : sqrt(discriminant);
                float crossing=along*radial>0. ? -c/(along+radial) : (radial-along)/speed2;
                if (!control && crossing>0. && crossing<h) pin_horizon_atomic_min(root,asuint(crossing));
            }
        }
        jointLinear(a,b,ra,rb,n,target,force);
    } else if (kind==6u) {
        // Piston: free/limited linear X and angular X, locked linear Y/Z and angular Y/Z.
        if ((flags & 0x200u) != 0u) {
            float2 l0 = joint_dof_limits_load(6u*j+0u);
            jointLinearLimit(a, b, ra, rb, x, dot(delta, x), l0.x, l0.y, h, correction, physical, force);
        }
        jointLinear(a, b, ra, rb, y, correction * dot(delta, y), force);
        jointLinear(a, b, ra, rb, z, correction * dot(delta, z), force);
        float4 rel = composeJoint(conjugateJoint(fa), fb);
        if (rel.w < 0.) rel = -rel;
        float principal = 2. * atan2(rel.x, rel.w);
        float angle = principal + 6.28318530718 * round((joint_angle_load(j) - principal) / 6.28318530718);
        joint_next_angle_store(j, angle);
        if ((flags & 0x1000u) != 0u) {
            float2 a0 = joint_dof_limits_load(6u*j+3u);
            float tx = dot(x, torque);
            jointAngularLimit(a, b, x, angle, a0.x, a0.y, h, correction, physical, tx, torque);
        }
        float3 xb = jointVector(fb, float3(1, 0, 0));
        float3 swing = cross(x, xb);
        float sine = length(swing), cosine = clamp(dot(x, xb), -1., 1.);
        float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                   : (cosine < 0. ? 3.14159265 * y : swing);
        jointAngular(a, b, y, correction * dot(y, align), torque);
        jointAngular(a, b, z, correction * dot(z, align), torque);
    } else if (kind==7u || kind==8u) {
        // Generic 6-DOF (kind 7) and 6-DOF Spring (kind 8).
        bool runSpring = kind == 8u && (local_sweeps_load(ia) == 0u || local_reset_load(ia) == 1u);
        float3 linAx[3] = { x, y, z };
        for (uint k=0u; k<3u; ++k) {
            float coord = dot(delta, linAx[k]);
            if ((flags & (1u << (9u+k))) != 0u) {
                float2 lim = joint_dof_limits_load(6u*j+k);
                jointLinearLimit(a, b, ra, rb, linAx[k], coord, lim.x, lim.y, h, correction, physical, force);
            }
            if (runSpring && (flags & (1u << (1u+k))) != 0u) {
                float4 sp = joint_dof_spring_load(6u*j+k);
                float sl = k==0u ? springLin.x : (k==1u ? springLin.y : springLin.z);
                jointLinearSpringRow(a, b, ra, rb, linAx[k], coord, sp, dt, sl);
                if (k==0u) springLin.x = sl; else if (k==1u) springLin.y = sl; else springLin.z = sl;
            }
        }
        worldSpringF = springLin.x * x + springLin.y * y + springLin.z * z;
        uint angMode = (flags >> 17u) & 7u;
        float4 rel = composeJoint(conjugateJoint(fa), fb);
        if (rel.w < 0.) rel = -rel;
        if (angMode == 1u) {
            float3 err = 2. * rel.xyz;
            jointAngular(a, b, x, correction * err.x, torque);
            jointAngular(a, b, y, correction * err.y, torque);
            jointAngular(a, b, z, correction * err.z, torque);
        } else if (angMode >= 2u && angMode <= 4u) {
            uint u = angMode - 2u;
            float3 ua = u==0u ? x : (u==1u ? y : z);
            float3 va = u==0u ? y : (u==1u ? z : x);
            float3 wa = u==0u ? z : (u==1u ? x : y);
            float3 ub = jointVector(fb, u==0u ? float3(1,0,0) : (u==1u ? float3(0,1,0) : float3(0,0,1)));
            float comp = u==0u ? rel.x : (u==1u ? rel.y : rel.z);
            float principal = 2. * atan2(comp, rel.w);
            float angle = principal + 6.28318530718 * round((joint_angle_load(j) - principal) / 6.28318530718);
            joint_next_angle_store(j, angle);
            if ((flags & (1u << (12u+u))) != 0u) {
                float2 lim = joint_dof_limits_load(6u*j+3u+u);
                float tu = dot(ua, torque);
                jointAngularLimit(a, b, ua, angle, lim.x, lim.y, h, correction, physical, tu, torque);
            }
            if (runSpring && (flags & (1u << (4u+u))) != 0u) {
                float4 sp = joint_dof_spring_load(6u*j+3u+u);
                float sa = u==0u ? springAng.x : (u==1u ? springAng.y : springAng.z);
                jointAngularSpringRow(a, b, ua, angle, sp, dt, sa);
                if (u==0u) springAng.x = sa; else if (u==1u) springAng.y = sa; else springAng.z = sa;
                worldSpringM = ua * sa;
            }
            float3 swing = cross(ua, ub);
            float sine = length(swing), cosine = clamp(dot(ua, ub), -1., 1.);
            float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                       : (cosine < 0. ? 3.14159265 * va : swing);
            jointAngular(a, b, va, correction * dot(va, align), torque);
            jointAngular(a, b, wa, correction * dot(wa, align), torque);
        } else {
            float3 angs, ea0, ea1, ea2;
            jointEulerXYZ(fb, x, y, z, angs, ea0, ea1, ea2);
            float3 eAx[3] = { ea0, ea1, ea2 };
            float3 dec = decoupleEuler(torque, ea0, ea1, ea2);
            for (uint k=0u; k<3u; ++k) {
                float c = k==0u ? angs.x : (k==1u ? angs.y : angs.z);
                if ((flags & (1u << (12u+k))) != 0u) {
                    float2 lim = joint_dof_limits_load(6u*j+3u+k);
                    float tk = k==0u ? dec.x : (k==1u ? dec.y : dec.z);
                    jointAngularLimit(a, b, eAx[k], c, lim.x, lim.y, h, correction, physical, tk, torque);
                    if (k==0u) dec.x = tk; else if (k==1u) dec.y = tk; else dec.z = tk;
                }
                if (runSpring && (flags & (1u << (4u+k))) != 0u) {
                    float4 sp = joint_dof_spring_load(6u*j+3u+k);
                    float sa = k==0u ? springAng.x : (k==1u ? springAng.y : springAng.z);
                    jointAngularSpringRow(a, b, eAx[k], c, sp, dt, sa);
                    if (k==0u) springAng.x = sa; else if (k==1u) springAng.y = sa; else springAng.z = sa;
                }
            }
            worldSpringM = springAng.x * ea0 + springAng.y * ea1 + springAng.z * ea2;
        }
    } else if (kind==9u) {
        // Motor: drives body a relative to b along/around frame A's +X (matching Blender MOTOR).
        float hMotor = (local_sweeps_load(ia) == 0u || local_reset_load(ia) == 1u) ? dt : h;
        if ((flags & 0x80u) != 0u) {
            float2 mp = joint_dof_limits_load(6u*j+0u);
            float v = dot(x, b.v + cross(b.w, rb) - a.v - cross(a.w, ra));
            float k = dot(x, response(a, ra, x) + response(b, rb, x));
            if (k > 1e-30 && finiteScalar(k)) {
                float oldImp = dot(x, force);
                float maxImp = mp.y < 3.4e38 ? mp.y * hMotor : 3.4e38;
                float nextImp = clamp(oldImp + (-mp.x - v) / k, -maxImp, maxImp);
                float dLam = nextImp - oldImp;
                if (finiteScalar(dLam)) {
                    float3 imp = x * dLam;
                    applyImpulse(a, ra, -imp);
                    applyImpulse(b, rb, imp);
                    force += imp;
                }
            }
        }
        if ((flags & 0x100u) != 0u) {
            float2 mp = joint_dof_limits_load(6u*j+3u);
            float v = dot(x, b.w - a.w);
            float k = dot(x, inverseInertia(a, x) + inverseInertia(b, x));
            if (k > 1e-30 && finiteScalar(k)) {
                float oldImp = dot(x, torque);
                float maxImp = mp.y < 3.4e38 ? mp.y * hMotor : 3.4e38;
                float nextImp = clamp(oldImp + (-mp.x - v) / k, -maxImp, maxImp);
                float dLam = nextImp - oldImp;
                if (finiteScalar(dLam)) {
                    float3 imp = x * dLam;
                    a.w -= inverseInertia(a, imp);
                    b.w += inverseInertia(b, imp);
                    torque += imp;
                }
            }
        }
    } else if (kind==10u) {
        // Cone-Twist (adapted from Bullet btConeTwistConstraint, zlib):
        // locks 3 linear DOFs + elliptical swing cone + decoupled twist around frame B's +X.
        jointLinear(a, b, ra, rb, x, correction * dot(delta, x), force);
        jointLinear(a, b, ra, rb, y, correction * dot(delta, y), force);
        jointLinear(a, b, ra, rb, z, correction * dot(delta, z), force);
        float4 rel = composeJoint(conjugateJoint(fa), fb);
        if (rel.w < 0.) rel = -rel;
        float twLen = length(float2(rel.x, rel.w));
        float4 qTwist = twLen > 1e-6 ? float4(rel.x / twLen, 0., 0., rel.w / twLen) : float4(0., 0., 0., 1.);
        float4 qSwing = composeJoint(rel, conjugateJoint(qTwist));
        float3 xb = jointVector(fb, float3(1, 0, 0));
        float sinHalf = length(float2(qSwing.y, qSwing.z));
        float thetaSwing = 2. * atan2(sinHalf, max(qSwing.w, 0.));
        float2 thetaYZ = sinHalf > 1e-6 ? float2(qSwing.y, qSwing.z) * (thetaSwing / sinHalf)
                                        : 2. * float2(qSwing.y, qSwing.z);
        bool hasSwing = (flags & 0x8000u) != 0u;
        bool hasTwist = (flags & 0x10000u) != 0u;
        float2 sLim = hasSwing ? joint_dof_limits_load(6u*j+4u) : float2(3.14159265, 3.14159265);
        float3 nSwing = y;
        bool useEllipse = hasSwing && sLim.x > 0. && sLim.y > 0. && sinHalf > 1e-6;
        float sCoord = 0., sHi = 3.4e38;
        if (useEllipse) {
            float invSy2 = 1. / (sLim.x * sLim.x), invSz2 = 1. / (sLim.y * sLim.y);
            float ellipse = thetaYZ.x * thetaYZ.x * invSy2 + thetaYZ.y * thetaYZ.y * invSz2;
            float2 grad = float2(thetaYZ.x * invSy2, thetaYZ.y * invSz2);
            float gLen = length(grad);
            if (gLen > 1e-12 && ellipse > 1e-12) {
                float2 nLocal = grad / gLen;
                nSwing = nLocal.x * y + nLocal.y * z;
                sCoord = dot(nLocal, thetaYZ);
                sHi = sCoord / sqrt(ellipse);
            } else {
                useEllipse = false;
            }
        }
        float tx = dot(xb, torque), ts = dot(nSwing, torque);
        if (useEllipse && hasTwist) {
            float s = dot(xb, nSwing);
            float den = 1. - s * s;
            if (den > 1e-4) {
                float d0 = tx, d1 = ts;
                tx = (d0 - s * d1) / den;
                ts = (d1 - s * d0) / den;
            }
        }
        if (hasTwist) {
            float2 tLim = joint_dof_limits_load(6u*j+3u);
            float principal = 2. * atan2(qTwist.x, qTwist.w);
            float twistAngle = principal + 6.28318530718 * round((joint_angle_load(j) - principal) / 6.28318530718);
            joint_next_angle_store(j, twistAngle);
            jointAngularLimit(a, b, xb, twistAngle, tLim.x, tLim.y, h, correction, physical, tx, torque);
        }
        if (hasSwing) {
            if (sLim.x == 0. && sLim.y == 0.) {
                float3 swing = cross(x, xb);
                float sine = length(swing), cosine = clamp(dot(x, xb), -1., 1.);
                float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                           : (cosine < 0. ? 3.14159265 * y : swing);
                jointAngular(a, b, y, correction * dot(y, align), torque);
                jointAngular(a, b, z, correction * dot(z, align), torque);
            } else if (sLim.x == 0.) {
                jointAngular(a, b, y, correction * thetaYZ.x, torque);
                float tz = dot(z, torque);
                jointAngularLimit(a, b, z, thetaYZ.y, -sLim.y, sLim.y, h, correction, physical, tz, torque);
            } else if (sLim.y == 0.) {
                float ty = dot(y, torque);
                jointAngularLimit(a, b, y, thetaYZ.x, -sLim.x, sLim.x, h, correction, physical, ty, torque);
                jointAngular(a, b, z, correction * thetaYZ.y, torque);
            } else if (useEllipse) {
                jointAngularLimit(a, b, nSwing, sCoord, -3.4028234e38, sHi, h, correction, physical, ts, torque);
            }
        }
    } else {
        if (kind==1) {
            // The line fixed in A moves at the velocity of its point opposite the carriage.
            float v=dot(x,b.v+cross(b.w,rb)-a.v-cross(a.w,ra));
            float freeSpeed=v-dot(x,response(a,ra,x)+response(b,rb,x))*dot(x,force);
            jointLinear(a,b,ra,rb,x,jointTarget(dot(delta,x),freeSpeed,limits.x,limits.y,h,physical),force);
        } else jointLinear(a,b,ra,rb,x,correction*dot(delta,x),force);
        jointLinear(a,b,ra,rb,y,correction*dot(delta,y),force);
        jointLinear(a,b,ra,rb,z,correction*dot(delta,z),force);
        if (kind==5 && impactPhase) {
            // Clamp linear impact delta before solving angular rows so asymmetric
            // lever arms cannot inject phantom spin into the angular reaction.
            float3 excessF;
            if (clampGlueDelta(joint_support_linear_load(j),force,limits.z,excessF)) {
                applyImpulse(a,ra,excessF);
                applyImpulse(b,rb,-excessF);
            }
        }
        if (kind!=2) {
            float4 rel=composeJoint(conjugateJoint(fa),fb);
            if (rel.w<0.) rel=-rel;
            float3 err=2.*rel.xyz;
            if (kind==0) {
                float2 twist=rel.xw;
                float principal=2.*atan2(twist.x,twist.y);
                float previous=joint_angle_load(j);
                float angle=principal+6.28318530718*round((previous-principal)/6.28318530718);
                joint_next_angle_store(j,angle);
                float speed=dot(x,b.w-a.w);
                float freeSpeed=speed-dot(x,inverseInertia(a,x)+inverseInertia(b,x))*dot(x,torque);
                jointAngular(a,b,x,jointTarget(angle,freeSpeed,limits.x,limits.y,h,physical),torque);
                float3 xb=jointVector(fb,float3(1,0,0));
                float3 swing=cross(x,xb);
                float sine=length(swing), cosine=clamp(dot(x,xb),-1.,1.);
                // Opposite axes also need a correcting row. Use a tangent
                // from the authored frame at the ambiguous half turn.
                float3 align=sine>1e-6 ? swing*(atan2(sine,cosine)/sine)
                                       : (cosine<0. ? 3.14159265*y : swing);
                err.y=dot(y,align); err.z=dot(z,align);
            } else jointAngular(a,b,x,correction*err.x,torque);
            jointAngular(a,b,y,correction*err.y,torque);
            jointAngular(a,b,z,correction*err.z,torque);
            if (kind==5 && impactPhase) {
                float3 excessM;
                if (clampGlueDelta(joint_support_angular_load(j),torque,limits.w,excessM)) {
                    a.w+=inverseInertia(a,excessM);
                    b.w-=inverseInertia(b,excessM);
                }
            }
        }
    }
    writeBody(ia,a);
    if (!world) writeBody(ib,b);
    joint_iter_linear_store(j,force); joint_iter_angular_store(j,torque);
    joint_spring_linear_store(j,springLin); joint_spring_angular_store(j,springAng);
    if (saveSupport) {
        joint_support_linear_store(j,force);
        joint_support_angular_store(j,torque);
        joint_spring_support_linear_store(j,springLin);
        joint_spring_support_angular_store(j,springAng);
    }
    if (saveReaction) {
        joint_reaction_store(j,force + worldSpringF);
        joint_couple_store(j,torque + worldSpringM);
    }
    float dv = max(length(a.v - va0), length(b.v - vb0));
    float dw = max(length(a.w - wa0), length(b.w - wb0));
    return max(dv, dw);
}

float jointPushLinear(inout Body a, inout Body b, float3 ra, float3 rb, float3 n, float target, int signMode) {
    float speed = dot(n, b.v + cross(b.w, rb) - a.v - cross(a.w, ra));
    float k = dot(n, response(a, ra, n) + response(b, rb, n));
    if (!(k > 1e-30) || !finiteScalar(k)) return 0.;
    float dv = target - speed;
    if (signMode > 0 && dv <= 0.) return 0.;
    if (signMode < 0 && dv >= 0.) return 0.;
    float mag = dv / k;
    if (!finiteScalar(mag)) return 0.;
    float3 impulse = n * mag;
    applyImpulse(a, ra, -impulse);
    applyImpulse(b, rb, impulse);
    return abs(dv);
}

float jointPushAngular(inout Body a, inout Body b, float3 n, float target, int signMode) {
    float speed = dot(n, b.w - a.w);
    float k = dot(n, inverseInertia(a, n) + inverseInertia(b, n));
    if (!(k > 1e-30) || !finiteScalar(k)) return 0.;
    float dv = target - speed;
    if (signMode > 0 && dv <= 0.) return 0.;
    if (signMode < 0 && dv >= 0.) return 0.;
    float mag = dv / k;
    if (!finiteScalar(mag)) return 0.;
    float3 impulse = n * mag;
    a.w -= inverseInertia(a, impulse);
    b.w += inverseInertia(b, impulse);
    return abs(dv);
}

// Keep joint anchors coupled during the velocity-free contact push pass
// without modifying joint_reaction, joint_couple, joint_iter_*, or pin_horizon.
float solveJointPush(uint j, float dt) {
    uint ia = joint_endpoint_load(2 * j), ib = joint_endpoint_load(2 * j + 1);
    if (joint_broken_load(j) != 0) return 0.;
    bool world = ib == 0xffffffff;
    PairPose pose = (PairPose)0; pose.collider = 0xffffffff; pose.horizon = dt;
    if (!world) pose = samplePairPose(ia, ib, dt);
    Body a = readBody(pose, ia);
    Body b = (Body)0;
    float4 qa = pairRotation(pose, ia), qb = float4(0., 0., 0., 1.);
    if (!world) { b = readBody(pose, ib); qb = pairRotation(pose, ib); }
    float3 ra = jointVector(qa, joint_translation_load(2 * j));
    float3 rb = jointVector(qb, joint_translation_load(2 * j + 1));
    float3 delta = (b.centre - a.centre) + (rb - ra);
    float4 fa = composeJoint(qa, joint_rotation_load(2 * j));
    float4 fb = composeJoint(qb, joint_rotation_load(2 * j + 1));
    float3 x = jointVector(fa, float3(1, 0, 0)), y = jointVector(fa, float3(0, 1, 0)), z = cross(x, y);
    float h = max(min(local_left_load(ia), pose.horizon), 1e-8);
    float correction = -0.2 / dt;
    uint kind = joint_kind_load(j);
    uint flags = joint_flags_load(j);
    float4 limits = joint_limits_load(j);
    if (kind == 4 && limits.y == 0.) kind = 2;
    if (kind == 9u) return 0.;
    if (kind == 1) ra += x * dot(delta, x);
    else if (kind == 6u || kind == 7u || kind == 8u) ra += delta;
    float change = 0.;
    if (kind == 4) {
        float lengthNow = length(delta);
        float3 n = lengthNow > 1e-8 ? delta / lengthNow : x;
        if (limits.x == limits.y) {
            change = max(change, jointPushLinear(a, b, ra, rb, n, (limits.x - lengthNow) / h, 0));
        } else {
            if (limits.x > 0. && lengthNow <= limits.x)
                change = max(change, jointPushLinear(a, b, ra, rb, n, (limits.x - lengthNow) / h, 1));
            if (lengthNow >= limits.y)
                change = max(change, jointPushLinear(a, b, ra, rb, n, (limits.y - lengthNow) / h, -1));
        }
    } else if (kind == 6u) {
        if ((flags & 0x200u) != 0u) {
            float2 l0 = joint_dof_limits_load(6u * j + 0u);
            float coord = dot(delta, x);
            if (l0.x == l0.y) change = max(change, jointPushLinear(a, b, ra, rb, x, correction * (coord - l0.x), 0));
            else if (coord <= l0.x) change = max(change, jointPushLinear(a, b, ra, rb, x, (l0.x - coord) / h, 1));
            else if (coord >= l0.y) change = max(change, jointPushLinear(a, b, ra, rb, x, (l0.y - coord) / h, -1));
        }
        change = max(change, jointPushLinear(a, b, ra, rb, y, correction * dot(delta, y), 0));
        change = max(change, jointPushLinear(a, b, ra, rb, z, correction * dot(delta, z), 0));
        float4 rel = composeJoint(conjugateJoint(fa), fb);
        if (rel.w < 0.) rel = -rel;
        if ((flags & 0x1000u) != 0u) {
            float2 a0 = joint_dof_limits_load(6u * j + 3u);
            float principal = 2. * atan2(rel.x, rel.w);
            float angle = principal + 6.28318530718 * round((joint_angle_load(j) - principal) / 6.28318530718);
            if (a0.x == a0.y) change = max(change, jointPushAngular(a, b, x, correction * (angle - a0.x), 0));
            else if (angle <= a0.x) change = max(change, jointPushAngular(a, b, x, (a0.x - angle) / h, 1));
            else if (angle >= a0.y) change = max(change, jointPushAngular(a, b, x, (a0.y - angle) / h, -1));
        }
        float3 xb = jointVector(fb, float3(1, 0, 0));
        float3 swing = cross(x, xb);
        float sine = length(swing), cosine = clamp(dot(x, xb), -1., 1.);
        float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                   : (cosine < 0. ? 3.14159265 * y : swing);
        change = max(change, jointPushAngular(a, b, y, correction * dot(y, align), 0));
        change = max(change, jointPushAngular(a, b, z, correction * dot(z, align), 0));
    } else if (kind == 7u || kind == 8u) {
        float3 linAx[3] = { x, y, z };
        for (uint k = 0u; k < 3u; ++k) {
            if ((flags & (1u << (9u + k))) == 0u) continue;
            float2 lim = joint_dof_limits_load(6u * j + k);
            float coord = dot(delta, linAx[k]);
            if (lim.x == lim.y) change = max(change, jointPushLinear(a, b, ra, rb, linAx[k], correction * (coord - lim.x), 0));
            else if (coord <= lim.x) change = max(change, jointPushLinear(a, b, ra, rb, linAx[k], (lim.x - coord) / h, 1));
            else if (coord >= lim.y) change = max(change, jointPushLinear(a, b, ra, rb, linAx[k], (lim.y - coord) / h, -1));
        }
        uint angMode = (flags >> 17u) & 7u;
        float4 rel = composeJoint(conjugateJoint(fa), fb);
        if (rel.w < 0.) rel = -rel;
        if (angMode == 1u) {
            float3 err = 2. * rel.xyz;
            change = max(change, jointPushAngular(a, b, x, correction * err.x, 0));
            change = max(change, jointPushAngular(a, b, y, correction * err.y, 0));
            change = max(change, jointPushAngular(a, b, z, correction * err.z, 0));
        } else if (angMode >= 2u && angMode <= 4u) {
            uint u = angMode - 2u;
            float3 ua = u == 0u ? x : (u == 1u ? y : z);
            float3 va = u == 0u ? y : (u == 1u ? z : x);
            float3 wa = u == 0u ? z : (u == 1u ? x : y);
            float3 ub = jointVector(fb, u == 0u ? float3(1, 0, 0) : (u == 1u ? float3(0, 1, 0) : float3(0, 0, 1)));
            if ((flags & (1u << (12u + u))) != 0u) {
                float2 lim = joint_dof_limits_load(6u * j + 3u + u);
                float comp = u == 0u ? rel.x : (u == 1u ? rel.y : rel.z);
                float principal = 2. * atan2(comp, rel.w);
                float angle = principal + 6.28318530718 * round((joint_angle_load(j) - principal) / 6.28318530718);
                if (lim.x == lim.y) change = max(change, jointPushAngular(a, b, ua, correction * (angle - lim.x), 0));
                else if (angle <= lim.x) change = max(change, jointPushAngular(a, b, ua, (lim.x - angle) / h, 1));
                else if (angle >= lim.y) change = max(change, jointPushAngular(a, b, ua, (lim.y - angle) / h, -1));
            }
            float3 swing = cross(ua, ub);
            float sine = length(swing), cosine = clamp(dot(ua, ub), -1., 1.);
            float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                       : (cosine < 0. ? 3.14159265 * va : swing);
            change = max(change, jointPushAngular(a, b, va, correction * dot(va, align), 0));
            change = max(change, jointPushAngular(a, b, wa, correction * dot(wa, align), 0));
        } else {
            float3 angs, ea0, ea1, ea2;
            jointEulerXYZ(fb, x, y, z, angs, ea0, ea1, ea2);
            float3 eAx[3] = { ea0, ea1, ea2 };
            for (uint k = 0u; k < 3u; ++k) {
                if ((flags & (1u << (12u + k))) == 0u) continue;
                float2 lim = joint_dof_limits_load(6u * j + 3u + k);
                float c = k == 0u ? angs.x : (k == 1u ? angs.y : angs.z);
                if (lim.x == lim.y) change = max(change, jointPushAngular(a, b, eAx[k], correction * (c - lim.x), 0));
                else if (c <= lim.x) change = max(change, jointPushAngular(a, b, eAx[k], (lim.x - c) / h, 1));
                else if (c >= lim.y) change = max(change, jointPushAngular(a, b, eAx[k], (lim.y - c) / h, -1));
            }
        }
    } else if (kind == 10u) {
        change = max(change, jointPushLinear(a, b, ra, rb, x, correction * dot(delta, x), 0));
        change = max(change, jointPushLinear(a, b, ra, rb, y, correction * dot(delta, y), 0));
        change = max(change, jointPushLinear(a, b, ra, rb, z, correction * dot(delta, z), 0));
        float4 rel = composeJoint(conjugateJoint(fa), fb);
        if (rel.w < 0.) rel = -rel;
        float twLen = length(float2(rel.x, rel.w));
        float4 qTwist = twLen > 1e-6 ? float4(rel.x / twLen, 0., 0., rel.w / twLen) : float4(0., 0., 0., 1.);
        float4 qSwing = composeJoint(rel, conjugateJoint(qTwist));
        float3 xb = jointVector(fb, float3(1, 0, 0));
        if ((flags & 0x10000u) != 0u) {
            float2 tLim = joint_dof_limits_load(6u * j + 3u);
            float principal = 2. * atan2(qTwist.x, qTwist.w);
            float twistAngle = principal + 6.28318530718 * round((joint_angle_load(j) - principal) / 6.28318530718);
            if (tLim.x == tLim.y) change = max(change, jointPushAngular(a, b, xb, correction * (twistAngle - tLim.x), 0));
            else if (twistAngle <= tLim.x) change = max(change, jointPushAngular(a, b, xb, (tLim.x - twistAngle) / h, 1));
            else if (twistAngle >= tLim.y) change = max(change, jointPushAngular(a, b, xb, (tLim.y - twistAngle) / h, -1));
        }
        if ((flags & 0x8000u) != 0u) {
            float2 sLim = joint_dof_limits_load(6u * j + 4u);
            float sinHalf = length(float2(qSwing.y, qSwing.z));
            float thetaSwing = 2. * atan2(sinHalf, max(qSwing.w, 0.));
            float2 thetaYZ = sinHalf > 1e-6 ? float2(qSwing.y, qSwing.z) * (thetaSwing / sinHalf)
                                            : 2. * float2(qSwing.y, qSwing.z);
            if (sLim.x == 0. && sLim.y == 0.) {
                float3 swing = cross(x, xb);
                float sine = length(swing), cosine = clamp(dot(x, xb), -1., 1.);
                float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                           : (cosine < 0. ? 3.14159265 * y : swing);
                change = max(change, jointPushAngular(a, b, y, correction * dot(y, align), 0));
                change = max(change, jointPushAngular(a, b, z, correction * dot(z, align), 0));
            } else if (sLim.x == 0.) {
                change = max(change, jointPushAngular(a, b, y, correction * thetaYZ.x, 0));
                if (thetaYZ.y <= -sLim.y) change = max(change, jointPushAngular(a, b, z, (-sLim.y - thetaYZ.y) / h, 1));
                else if (thetaYZ.y >= sLim.y) change = max(change, jointPushAngular(a, b, z, (sLim.y - thetaYZ.y) / h, -1));
            } else if (sLim.y == 0.) {
                if (thetaYZ.x <= -sLim.x) change = max(change, jointPushAngular(a, b, y, (-sLim.x - thetaYZ.x) / h, 1));
                else if (thetaYZ.x >= sLim.x) change = max(change, jointPushAngular(a, b, y, (sLim.x - thetaYZ.x) / h, -1));
                change = max(change, jointPushAngular(a, b, z, correction * thetaYZ.y, 0));
            } else if (sinHalf > 1e-6) {
                float invSy2 = 1. / (sLim.x * sLim.x), invSz2 = 1. / (sLim.y * sLim.y);
                float ellipse = thetaYZ.x * thetaYZ.x * invSy2 + thetaYZ.y * thetaYZ.y * invSz2;
                if (ellipse >= 1.) {
                    float2 grad = float2(thetaYZ.x * invSy2, thetaYZ.y * invSz2);
                    float gLen = length(grad);
                    if (gLen > 1e-12) {
                        float2 nLocal = grad / gLen;
                        float3 nSwing = nLocal.x * y + nLocal.y * z;
                        float sCoord = dot(nLocal, thetaYZ);
                        float sHi = sCoord / sqrt(ellipse);
                        change = max(change, jointPushAngular(a, b, nSwing, (sHi - sCoord) / h, -1));
                    }
                }
            }
        }
    } else {
        if (kind == 1) {
            float coord = dot(delta, x);
            if (limits.x == limits.y)
                change = max(change, jointPushLinear(a, b, ra, rb, x, (limits.x - coord) / h, 0));
            else if (coord <= limits.x)
                change = max(change, jointPushLinear(a, b, ra, rb, x, (limits.x - coord) / h, 1));
            else if (coord >= limits.y)
                change = max(change, jointPushLinear(a, b, ra, rb, x, (limits.y - coord) / h, -1));
        } else {
            change = max(change, jointPushLinear(a, b, ra, rb, x, correction * dot(delta, x), 0));
        }
        change = max(change, jointPushLinear(a, b, ra, rb, y, correction * dot(delta, y), 0));
        change = max(change, jointPushLinear(a, b, ra, rb, z, correction * dot(delta, z), 0));
        if (kind != 2) {
            float4 rel = composeJoint(conjugateJoint(fa), fb);
            if (rel.w < 0.) rel = -rel;
            float3 err = 2. * rel.xyz;
            if (kind == 0) {
                float2 twist = rel.xw;
                float principal = 2. * atan2(twist.x, twist.y);
                float previous = joint_angle_load(j);
                float angle = principal + 6.28318530718 * round((previous - principal) / 6.28318530718);
                if (limits.x == limits.y)
                    change = max(change, jointPushAngular(a, b, x, (limits.x - angle) / h, 0));
                else if (angle <= limits.x)
                    change = max(change, jointPushAngular(a, b, x, (limits.x - angle) / h, 1));
                else if (angle >= limits.y)
                    change = max(change, jointPushAngular(a, b, x, (limits.y - angle) / h, -1));
                float3 xb = jointVector(fb, float3(1, 0, 0));
                float3 swing = cross(x, xb);
                float sine = length(swing), cosine = clamp(dot(x, xb), -1., 1.);
                float3 align = sine > 1e-6 ? swing * (atan2(sine, cosine) / sine)
                                           : (cosine < 0. ? 3.14159265 * y : swing);
                err.y = dot(y, align); err.z = dot(z, align);
            } else {
                change = max(change, jointPushAngular(a, b, x, correction * err.x, 0));
            }
            change = max(change, jointPushAngular(a, b, y, correction * err.y, 0));
            change = max(change, jointPushAngular(a, b, z, correction * err.z, 0));
        }
    }
    writeBody(ia, a);
    if (!world) writeBody(ib, b);
    return change;
}
#endif

// One complete 64-lane workgroup owns each dynamic island. A colour has
// disjoint writable bodies. Fixed bodies shared between islands are read-only.
void compute(ComputeContext ctx, Inputs inputs) {
    uint root = ctx.id.x / 64, lane = ctx.id.x % 64;
    if (remaining_load(0) <= 0. || required_load(0) > inputs.pair_capacity) return;
    uint size = island_size_load(root);
    // The wake pass assigns the same sleep state to every dynamic member.
    bool dense = inputs.max_rows != 0 && size > inputs.max_rows;
    if (dense || local_active_load(root)==0
#ifndef RIGID_JOINTS
        || size == 0
#endif
        || asleep_load(root) != 0) return;
    uint first = island_first_load(root), end = first + size;
    bool refine = local_sweeps_load(root)>0 && local_reset_load(root)==0 &&
        ctx.dt + local_step_load(root) == ctx.dt;
    // Refinement starts from the current velocities and accumulated patch
    // impulses. Applying the same warm-start impulse again double counts it.
    uint physicalIterations = 0;
#ifdef RIGID_JOINTS
    // First converge the simultaneous velocity constraints at their physical
    // targets. The following stabilization iterations retain those velocities
    // but cannot charge positional recovery against a seam's strength.
    bool measureLoad = inputs.measure_load != 0;
#else
    bool measureLoad = false;
#endif
    {
        uint hasImpact=0;
        for (uint i=first+lane; i<end; i+=64) {
            uint pair=dense ? colour_pairs_load(i) : island_pairs_load(i);
            if (impact_onset_load(pair)!=0 && speculative_load(pair)==0) hasImpact=1;
        }
        impactLanes[lane]=hasImpact;
        GroupMemoryBarrierWithGroupSync();
        if (lane==0) {
            for (uint i=1; i<64; ++i) hasImpact |= impactLanes[i];
            impactLanes[0]=hasImpact;
        }
        GroupMemoryBarrierWithGroupSync();
        if (dense) {
            if (lane==0) dense_impact_store(root,impactLanes[0]);
            return;
        }
        physicalIterations = inputs.iterations * (uint(measureLoad)+impactLanes[0]);
    }
#ifdef RIGID_JOINTS
    bool compareOnset = measureLoad && impactLanes[0]!=0;
    // From the same partially converged state, give support-only and impact
    // rows equal iteration budgets. Otherwise continued convergence of gravity
    // support alone appears as an impact reaction in distant joints.
    if (compareOnset) physicalIterations += inputs.iterations;
#endif
    uint iterLimit = inputs.iteration_limit;
    float tol = inputs.tolerance;
    bool checkedSettling = false;
    bool extendedUnconverged = false;
    bool hasJoints = false;
#ifdef RIGID_JOINTS
    {
        uint members = member_size_load(root), base = member_first_load(root);
        uint found = 0u;
        for (uint m = lane; m < members && found == 0u; m += 64u) {
            uint body = member_rows_load(base + m);
            if (joint_offsets_load(body) < joint_offsets_load(body + 1u)) found = 1u;
        }
        impactLanes[lane] = found;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            for (uint i = 1u; i < 64u; ++i) found |= impactLanes[i];
            impactLanes[0] = found;
        }
        GroupMemoryBarrierWithGroupSync();
        hasJoints = impactLanes[0] != 0u;
    }
#endif
    // Resident islands (any size, with or without joints) solve contacts at pure
    // physical velocity targets and resolve excess penetration via a
    // velocity-free split-impulse push pass below, preventing Baumgarte energy
    // explosions on high mass ratios.
    bool useSplit = !refine;
    for (uint iteration = refine ? 1 : 0; iteration <= physicalIterations + iterLimit; ++iteration) {
        float change = 0.;
        bool physical = physicalIterations != 0 && iteration <= physicalIterations;
#ifdef RIGID_JOINTS
        uint budget=inputs.iterations;
        bool checkpoint=compareOnset && iteration==budget+1;
        bool restore=compareOnset && iteration==2*budget+1;
        bool control=compareOnset && iteration>budget && iteration<=2*budget;
        uint members=member_size_load(root), base=member_first_load(root);
        if (checkpoint || restore) {
            for (uint m=lane; m<members; m+=64) {
                uint body=member_rows_load(base+m);
                if (checkpoint) {
                    support_velocity_store(body,velocity_load(body));
                    support_spin_store(body,angular_velocity_load(body));
                } else {
                    velocity_store(body,support_velocity_load(body));
                    angular_velocity_store(body,support_spin_load(body));
                }
            }
            DeviceMemoryBarrierWithGroupSync();
        }
#endif
        for (uint colour = first; colour < end;) {
            uint next = colour_end_load(colour);
            for (uint i = colour + lane; i < next; i += 64) {
                uint pair=island_pairs_load(i);
                bool warm=iteration==0;
#ifdef RIGID_JOINTS
                if (compareOnset) {
                    bool onset=impact_onset_load(pair)!=0 && speculative_load(pair)==0;
                    if (onset && iteration<=2*budget) continue;
                    if (!onset && (checkpoint || restore)) {
                        for (uint k=0; k<contact_count_load(pair); ++k) {
                            uint slot=4*pair+k;
                            if (checkpoint)
                                impact_impulse_store(slot,float4(tangent_impulse_load(slot),normal_impulse_load(slot)));
                            else {
                                float4 saved=impact_impulse_load(slot);
                                tangent_impulse_store(slot,saved.xyz);
                                normal_impulse_store(slot,saved.w);
                            }
                        }
                    }
                    if (onset && restore && !refine) solvePair(ctx.dt,pair,true,false,true);
                }
#endif
                change=max(change,solvePair(ctx.dt,pair,warm,refine,physical || useSplit));
                if (physical && iteration==physicalIterations && impact_onset_load(pair)!=0) {
                    for (uint k=0; k<contact_count_load(pair); ++k) {
                        uint slot=4*pair+k;
                        impact_impulse_store(slot,float4(tangent_impulse_load(slot),normal_impulse_load(slot)));
                    }
                }
            }
            DeviceMemoryBarrierWithGroupSync();
            colour = next;
        }
#ifdef RIGID_JOINTS
        bool scanColors = members * inputs.joint_colors > joint_kind_count;
        for (uint color=0; color<inputs.joint_colors; ++color) {
            if (scanColors) {
                uint cStart = joint_color_offsets_load(color), cEnd = joint_color_offsets_load(color + 1);
                for (uint k = cStart + lane; k < cEnd; k += 64) {
                    uint j = joint_color_rows_load(k);
                    if (parent_load(joint_endpoint_load(2*j)) == root) {
                        if (restore) {
                            float3 baseline=joint_reaction_load(j), couple=joint_couple_load(j);
                            joint_iter_linear_store(j,joint_support_linear_load(j));
                            joint_iter_angular_store(j,joint_support_angular_load(j));
                            joint_spring_linear_store(j,joint_spring_support_linear_load(j));
                            joint_spring_angular_store(j,joint_spring_support_angular_load(j));
                            joint_support_linear_store(j,baseline);
                            joint_support_angular_store(j,couple);
                        }
                        change = max(change, solveJoint(j,root,ctx.dt,iteration==0,iteration==(refine ? 1u : 0u),physical,
                                   physical || physicalIterations==0,physical && iteration==inputs.iterations,control,
                                   compareOnset && iteration>2*budget));
                    }
                }
            } else {
                for (uint m=lane; m<members; m+=64) {
                    uint body=member_rows_load(base+m);
                    for (uint e=joint_offsets_load(body); e<joint_offsets_load(body+1); ++e) {
                        uint j=joint_edges_load(e);
                        if (joint_endpoint_load(2*j)==body && joint_color_load(j)==color) {
                            if (restore) {
                                float3 baseline=joint_reaction_load(j), couple=joint_couple_load(j);
                                joint_iter_linear_store(j,joint_support_linear_load(j));
                                joint_iter_angular_store(j,joint_support_angular_load(j));
                                joint_spring_linear_store(j,joint_spring_support_linear_load(j));
                                joint_spring_angular_store(j,joint_spring_support_angular_load(j));
                                joint_support_linear_store(j,baseline);
                                joint_support_angular_store(j,couple);
                            }
                            change = max(change, solveJoint(j,root,ctx.dt,iteration==0,iteration==(refine ? 1u : 0u),physical,
                                       physical || physicalIterations==0,physical && iteration==inputs.iterations,control,
                                       compareOnset && iteration>2*budget));
                        }
                    }
                }
            }
            DeviceMemoryBarrierWithGroupSync();
        }
#endif
        if (iteration < physicalIterations + inputs.iterations) continue;
        laneChange[lane] = change;
        GroupMemoryBarrierWithGroupSync();
        float most = 0.;
        for (uint other = 0; other < 64; ++other) most = max(most, laneChange[other]);
        GroupMemoryBarrierWithGroupSync();
        // A tall settling stack (e.g. dry-stone wall dropped across a 1 mm gap)
        // can leave a 1-2 mm/s residual wave at the 12-iteration tolerance and
        // sway without sleeping. When the whole island is already quiet, allow
        // deeper convergence at a tighter tolerance; active piles keep the cap.
        if (!checkedSettling && !refine && size > 32) {
            checkedSettling = true;
            uint fast = 0;
            for (uint i = first + lane; i < end && fast == 0; i += 64) {
                uint pair = island_pairs_load(i);
                uint a = pair_a_load(pair), b = pair_b_load(pair);
                if (inverse_mass_load(a) > 0. && (dot(velocity_load(a), velocity_load(a)) > 4e-4 || dot(angular_velocity_load(a), angular_velocity_load(a)) > 1e-2)) fast = 1;
                if (inverse_mass_load(b) > 0. && (dot(velocity_load(b), velocity_load(b)) > 4e-4 || dot(angular_velocity_load(b), angular_velocity_load(b)) > 1e-2)) fast = 1;
            }
            impactLanes[lane] = fast;
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0) {
                for (uint other = 1; other < 64; ++other) fast |= impactLanes[other];
                impactLanes[0] = fast;
            }
            GroupMemoryBarrierWithGroupSync();
            if (impactLanes[0] == 0) {
                iterLimit = max(iterLimit, 4u * inputs.iterations);
                tol = min(tol, 0.1 * inputs.tolerance);
            }
        }
        if (most <= tol) break;
        // High mass-ratio stacks (e.g. heavy object landing on light blocks)
        // converge slowly under fixed 24-iteration PGS. Extend the budget on
        // small/medium unconverged islands while keeping converged islands free.
        if (!extendedUnconverged && !refine && !hasJoints && size <= 128u && iteration == physicalIterations + iterLimit) {
            extendedUnconverged = true;
            iterLimit = max(iterLimit, min(256u, 3072u / max(size, 1u)));
        }
    }
    if (!useSplit) return;
    // Only run the split-impulse push pass when at least one contact in this
    // island actually has excess penetration beyond slop (targets.y > targets.x).
    uint hasDepth = 0u;
    for (uint i = first + lane; i < end && hasDepth == 0u; i += 64u) {
        uint pair = island_pairs_load(i);
        if (speculative_load(pair) != 0) continue;
        uint pts = contact_count_load(pair);
        for (uint k = 0; k < pts; ++k) {
            float2 ts = target_speed_load(4u * pair + k);
            if (ts.y > max(0., ts.x) + 1e-6) { hasDepth = 1u; break; }
        }
    }
    impactLanes[lane] = hasDepth;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        for (uint other = 1; other < 64; ++other) hasDepth |= impactLanes[other];
        impactLanes[0] = hasDepth;
    }
    GroupMemoryBarrierWithGroupSync();
    if (impactLanes[0] == 0u) return;

#ifdef RIGID_JOINTS
    {
        uint members = member_size_load(root), base = member_first_load(root);
        for (uint m = lane; m < members; m += 64u) {
            uint body = member_rows_load(base + m);
            if (inverse_mass_load(body) > 0.) {
                physical_velocity_store(body, velocity_load(body));
                physical_spin_store(body, angular_velocity_load(body));
                has_push_store(body, 1u);
            }
        }
    }
    for (uint i = first + lane; i < end; i += 64u) {
        uint pair = island_pairs_load(i);
        if (speculative_load(pair) != 0) continue;
        uint pts = contact_count_load(pair);
        for (uint k = 0; k < pts; ++k) {
            uint slot = 4u * pair + k;
            target_speed_store(slot, float2(0., target_speed_load(slot).y));
        }
    }
#else
    for (uint i = first + lane; i < end; i += 64u) {
        uint pair = island_pairs_load(i);
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        if (inverse_mass_load(a) > 0.) {
            physical_velocity_store(a, velocity_load(a));
            physical_spin_store(a, angular_velocity_load(a));
            has_push_store(a, 1u);
        }
        if (inverse_mass_load(b) > 0.) {
            physical_velocity_store(b, velocity_load(b));
            physical_spin_store(b, angular_velocity_load(b));
            has_push_store(b, 1u);
        }
        if (speculative_load(pair) != 0) continue;
        uint pts = contact_count_load(pair);
        for (uint k = 0; k < pts; ++k) {
            uint slot = 4u * pair + k;
            target_speed_store(slot, float2(0., target_speed_load(slot).y));
        }
    }
#endif
    DeviceMemoryBarrierWithGroupSync();

    uint pushLimit = min(128u, max(16u, 2048u / max(size, 1u)));
    for (uint pushIter = 0; pushIter < pushLimit; ++pushIter) {
        float pushChange = 0.;
        for (uint colour = first; colour < end;) {
            uint next = colour_end_load(colour);
            for (uint i = colour + lane; i < next; i += 64u) {
                uint pair = island_pairs_load(i);
                pushChange = max(pushChange, solvePushPair(ctx.dt, pair));
            }
            DeviceMemoryBarrierWithGroupSync();
            colour = next;
        }
#ifdef RIGID_JOINTS
        if (hasJoints) {
            uint members = member_size_load(root), base = member_first_load(root);
            bool scanColors = members * inputs.joint_colors > joint_kind_count;
            for (uint color = 0; color < inputs.joint_colors; ++color) {
                if (scanColors) {
                    uint cStart = joint_color_offsets_load(color), cEnd = joint_color_offsets_load(color + 1);
                    for (uint k = cStart + lane; k < cEnd; k += 64u) {
                        uint j = joint_color_rows_load(k);
                        if (parent_load(joint_endpoint_load(2 * j)) == root)
                            pushChange = max(pushChange, solveJointPush(j, ctx.dt));
                    }
                } else {
                    for (uint m = lane; m < members; m += 64u) {
                        uint body = member_rows_load(base + m);
                        for (uint e = joint_offsets_load(body); e < joint_offsets_load(body + 1); ++e) {
                            uint j = joint_edges_load(e);
                            if (joint_endpoint_load(2 * j) == body && joint_color_load(j) == color)
                                pushChange = max(pushChange, solveJointPush(j, ctx.dt));
                        }
                    }
                }
                DeviceMemoryBarrierWithGroupSync();
            }
        }
#endif
        laneChange[lane] = pushChange;
        GroupMemoryBarrierWithGroupSync();
        float mostPush = 0.;
        for (uint other = 0; other < 64; ++other) mostPush = max(mostPush, laneChange[other]);
        GroupMemoryBarrierWithGroupSync();
        if (mostPush <= tol) break;
    }
}
