// Unbroken glue bonds couple pieces into one rigid assembly, eliminating
// iterative solver micro-gaps across intact seams while preserving total
// linear and angular momentum and exact rest-pose relative transforms.
struct Inputs {
    uint phase;
    uint body_count;
    uint pair_capacity;
};

static const uint GLUE_NONE = 0xffffffffu;
static const uint GLUE_CONFLICT = 0xfffffffeu;

float3 glueRotate(float4 q, float3 v) {
    float3 t = 2. * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float4 glueCompose(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
                  a.w * b.w - dot(a.xyz, b.xyz));
}

float4 glueConj(float4 q) {
    return float4(-q.xyz, q.w);
}

bool glueFiniteScalar(float x) {
    return (asuint(x) & 0x7f800000u) != 0x7f800000u;
}

bool glueFinite3(float3 v) {
    return !any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

float4 glueDeltaQuat(float3 w, float dt) {
    float speed = length(w);
    if (!glueFiniteScalar(speed) || speed == 0.) return float4(0., 0., 0., 1.);
    float halfAngle = 0.5 * dt * speed;
    float3 axis = w * (halfAngle > 1e-5 ? sin(halfAngle) / speed : 0.5 * dt);
    float4 dq = float4(axis, cos(halfAngle));
    float len = length(dq);
    return (len > 0. && glueFiniteScalar(len)) ? dq / len : float4(0., 0., 0., 1.);
}

uint glueRootOf(uint body) {
    uint p = glue_parent_load(body);
    while (p != body) {
        uint gp = glue_parent_load(p);
        if (gp != p) {
            glue_parent_atomic_min(body, gp);
            p = gp;
        }
        body = p;
        p = glue_parent_load(body);
    }
    return body;
}

void glueConnect(uint a, uint b) {
    while (true) {
        a = glueRootOf(a);
        b = glueRootOf(b);
        if (a == b) return;
        uint hi = max(a, b), lo = min(a, b);
        uint previous = glue_parent_atomic_compare_exchange(hi, hi, lo);
        if (previous == hi) return;
        a = previous;
        b = lo;
    }
}

float3 solveSym3(float3 c0, float3 c1, float3 c2, float3 rhs) {
    float scale = max(max(c0.x, c1.y), c2.z);
    if (!(scale > 0.) || !glueFiniteScalar(scale)) return float3(0.);
    float invS = 1. / scale;
    float a00 = c0.x * invS, a11 = c1.y * invS, a22 = c2.z * invS;
    float a01 = 0.5 * (c0.y + c1.x) * invS;
    float a02 = 0.5 * (c0.z + c2.x) * invS;
    float a12 = 0.5 * (c1.z + c2.y) * invS;
    float k00 = a11 * a22 - a12 * a12;
    float k01 = a02 * a12 - a01 * a22;
    float k02 = a01 * a12 - a02 * a11;
    float k11 = a00 * a22 - a02 * a02;
    float k12 = a01 * a02 - a00 * a12;
    float k22 = a00 * a11 - a01 * a01;
    float det = a00 * k00 + a01 * k01 + a02 * k02;
    if (!(det > 1e-20) || !glueFiniteScalar(det)) return float3(0.);
    float invDet = invS / det;
    float3 x = float3(
        k00 * rhs.x + k01 * rhs.y + k02 * rhs.z,
        k01 * rhs.x + k11 * rhs.y + k12 * rhs.z,
        k02 * rhs.x + k12 * rhs.y + k22 * rhs.z
    ) * invDet;
    return glueFinite3(x) ? x : float3(0.);
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint id = ctx.id.x;
    if (inputs.phase < 6u) {
        if (remaining_load(0) <= 0. || required_load(0) > inputs.pair_capacity) return;
    } else {
        if (advance_load(0) <= 0.) return;
    }

    if (inputs.phase == 0u) {
        if (id >= inputs.body_count) return;
        glue_parent_store(id, id);
        glue_anchor_store(id, 0u);
        glue_count_store(id, 0u);
        return;
    }

    if (inputs.phase == 1u) {
        if (id >= joint_kind_count) return;
        if (joint_kind_load(id) != 5u || joint_broken_load(id) != 0u) return;
        uint a = joint_endpoint_load(2u * id);
        uint b = joint_endpoint_load(2u * id + 1u);
        if (b == GLUE_NONE || inverse_mass_load(b) == 0.) return;
        if (local_active_load(a) == 0u || local_active_load(b) == 0u) return;
        if (asleep_load(a) != 0u || asleep_load(b) != 0u) return;
        glueConnect(a, b);
        return;
    }

    if (inputs.phase == 2u) {
        if (id >= inputs.body_count) return;
        if (local_active_load(id) == 0u || asleep_load(id) != 0u || inverse_mass_load(id) == 0.) return;
        uint root = glueRootOf(id);
        glue_parent_store(id, root);
        glue_count_atomic_add(root, 1u);
        return;
    }

    if (inputs.phase == 3u) {
        if (id >= joint_kind_count) return;
        if (joint_kind_load(id) != 5u || joint_broken_load(id) != 0u) return;
        uint a = joint_endpoint_load(2u * id);
        uint b = joint_endpoint_load(2u * id + 1u);
        if (b != GLUE_NONE && inverse_mass_load(b) > 0.) return;
        if (local_active_load(a) == 0u || asleep_load(a) != 0u) return;
        uint root = glue_parent_load(a);
        uint tag = 1u;
        if (b != GLUE_NONE) {
            bool multiKey = b < motion_range_count && motion_range_load(b).y != 0u;
            bool moving = changed_load(b) != 0u || any(velocity_load(b) != 0.) || any(angular_velocity_load(b) != 0.);
            if (multiKey) tag = GLUE_CONFLICT;
            else if (moving) tag = 2u + b;
        }
        uint cur = glue_anchor_load(root);
        while (cur != tag && cur != GLUE_CONFLICT) {
            uint next = (cur == 0u) ? tag : GLUE_CONFLICT;
            uint prev = glue_anchor_atomic_compare_exchange(root, cur, next);
            if (prev == cur) break;
            cur = prev;
        }
        return;
    }

    if (inputs.phase == 4u) {
        if (id >= inputs.body_count) return;
        if (local_active_load(id) == 0u || asleep_load(id) != 0u || inverse_mass_load(id) == 0.) return;
        if (glue_parent_load(id) != id) return;
        uint anchor = glue_anchor_load(id);
        uint count = glue_count_load(id);
        if (anchor == GLUE_CONFLICT || anchor == 1u) return;
        if (anchor == 0u && count < 2u) return;

        uint island = parent_load(id);
        uint base = member_first_load(island);
        uint members = member_size_load(island);

        float totalMass = 0.;
        float3 sumPos = float3(0.);
        float3 sumRest = float3(0.);
        float3 sumVel = float3(0.);
        float3 sumPhysVel = float3(0.);
        uint anyPush = 0u;

        for (uint k = 0u; k < members; ++k) {
            uint m = member_rows_load(base + k);
            if (glue_parent_load(m) != id) continue;
            if (local_active_load(m) == 0u || asleep_load(m) != 0u) continue;
            float invM = inverse_mass_load(m);
            if (!(invM > 0.)) continue;
            float mass = 1. / invM;
            totalMass += mass;
            sumPos += mass * position_load(m);
            sumRest += mass * glue_rest_pos_load(m);
            float3 v = velocity_load(m);
            sumVel += mass * v;
            uint push = has_push_load(m);
            anyPush |= push;
            sumPhysVel += mass * (push != 0u ? physical_velocity_load(m) : v);
        }
        if (!(totalMass > 0.) || !glueFiniteScalar(totalMass)) {
            glue_anchor_store(id, GLUE_CONFLICT);
            return;
        }
        float invTotal = 1. / totalMass;
        float3 C = sumPos * invTotal;
        float3 Crest = sumRest * invTotal;
        if (!glueFinite3(C) || !glueFinite3(Crest)) {
            glue_anchor_store(id, GLUE_CONFLICT);
            return;
        }

        if (anchor >= 2u) {
            uint c = anchor - 2u;
            glue_com_store(id, float4(C, totalMass));
            glue_rest_com_store(id, float4(Crest, 0.));
            glue_vcom_store(id, float4(velocity_load(c), 0.));
            glue_wcom_store(id, float4(angular_velocity_load(c), 0.));
            glue_phys_vcom_store(id, float4(position_load(c), 0.));
            glue_phys_wcom_store(id, float4(0.));
            return;
        }

        float3 vC = sumVel * invTotal;
        float3 pvC = sumPhysVel * invTotal;
        float3 I0 = float3(0.), I1 = float3(0.), I2 = float3(0.);
        float3 L = float3(0.), Lp = float3(0.);

        for (uint k = 0u; k < members; ++k) {
            uint m = member_rows_load(base + k);
            if (glue_parent_load(m) != id) continue;
            if (local_active_load(m) == 0u || asleep_load(m) != 0u) continue;
            float invM = inverse_mass_load(m);
            if (!(invM > 0.)) continue;
            float mass = 1. / invM;
            float3 r = position_load(m) - C;
            float4 q = rotation_load(m);
            float4 cq = glueConj(q);
            float3 ix = inertia_x_load(m), iy = inertia_y_load(m), iz = inertia_z_load(m);
            float3 ux = glueRotate(cq, float3(1., 0., 0.));
            float3 uy = glueRotate(cq, float3(0., 1., 0.));
            float3 uz = glueRotate(cq, float3(0., 0., 1.));
            float3 iw0 = glueRotate(q, ix * ux.x + iy * ux.y + iz * ux.z);
            float3 iw1 = glueRotate(q, ix * uy.x + iy * uy.y + iz * uy.z);
            float3 iw2 = glueRotate(q, ix * uz.x + iy * uz.y + iz * uz.z);

            I0 += iw0 + mass * float3(r.y * r.y + r.z * r.z, -r.x * r.y, -r.x * r.z);
            I1 += iw1 + mass * float3(-r.y * r.x, r.x * r.x + r.z * r.z, -r.y * r.z);
            I2 += iw2 + mass * float3(-r.z * r.x, -r.z * r.y, r.x * r.x + r.y * r.y);

            float3 v = velocity_load(m);
            float3 w = angular_velocity_load(m);
            L += iw0 * w.x + iw1 * w.y + iw2 * w.z + mass * cross(r, v - vC);
            if (anyPush != 0u) {
                uint push = has_push_load(m);
                float3 pv = push != 0u ? physical_velocity_load(m) : v;
                float3 pw = push != 0u ? physical_spin_load(m) : w;
                Lp += iw0 * pw.x + iw1 * pw.y + iw2 * pw.z + mass * cross(r, pv - pvC);
            }
        }

        float3 wG = solveSym3(I0, I1, I2, L);
        float3 pwG = anyPush != 0u ? solveSym3(I0, I1, I2, Lp) : wG;
        glue_com_store(id, float4(C, totalMass));
        glue_rest_com_store(id, float4(Crest, anyPush != 0u ? 1. : 0.));
        glue_vcom_store(id, float4(vC, 0.));
        glue_wcom_store(id, float4(wG, 0.));
        glue_phys_vcom_store(id, float4(pvC, 0.));
        glue_phys_wcom_store(id, float4(pwG, 0.));
        return;
    }

    if (inputs.phase == 5u) {
        if (id >= inputs.body_count) return;
        if (local_active_load(id) == 0u || asleep_load(id) != 0u || inverse_mass_load(id) == 0.) return;
        uint root = glue_parent_load(id);
        uint anchor = glue_anchor_load(root);
        if (anchor == GLUE_CONFLICT) return;
        if (anchor == 1u) {
            velocity_store(id, float3(0.));
            angular_velocity_store(id, float3(0.));
            if (has_push_load(id) != 0u) {
                physical_velocity_store(id, float3(0.));
                physical_spin_store(id, float3(0.));
                has_push_store(id, 0u);
            }
            return;
        }
        if (anchor >= 2u) {
            float3 pc = glue_phys_vcom_load(root).xyz;
            float3 vc = glue_vcom_load(root).xyz;
            float3 wc = glue_wcom_load(root).xyz;
            float3 v = vc + cross(wc, position_load(id) - pc);
            velocity_store(id, v);
            angular_velocity_store(id, wc);
            if (has_push_load(id) != 0u) {
                physical_velocity_store(id, v);
                physical_spin_store(id, wc);
                has_push_store(id, 0u);
            }
            return;
        }
        if (glue_count_load(root) < 2u) return;
        float3 C = glue_com_load(root).xyz;
        float3 r = position_load(id) - C;
        float3 vC = glue_vcom_load(root).xyz;
        float3 wG = glue_wcom_load(root).xyz;
        velocity_store(id, vC + cross(wG, r));
        angular_velocity_store(id, wG);
        if (glue_rest_com_load(root).w != 0.) {
            float3 pvC = glue_phys_vcom_load(root).xyz;
            float3 pwG = glue_phys_wcom_load(root).xyz;
            physical_velocity_store(id, pvC + cross(pwG, r));
            physical_spin_store(id, pwG);
            has_push_store(id, 1u);
        }
        return;
    }

    // Phase 6: after advance_pose, enforce exact rigid-body relative transforms
    // and rotated orbital velocities for every moving glue cluster.
    if (id >= inputs.body_count) return;
    if (local_reset_load(id) != 0u || inverse_mass_load(id) == 0.) return;
    float dt = local_step_load(id);
    if (dt <= 0. || asleep_load(id) != 0u) return;
    uint root = glue_parent_load(id);
    uint anchor = glue_anchor_load(root);
    if (anchor == GLUE_CONFLICT || anchor == 1u) return;
    if (anchor == 0u && glue_count_load(root) < 2u) return;

    float4 qCluster = glueCompose(rotation_load(root), glueConj(glue_rest_rot_load(root)));
    float qCLen = length(qCluster);
    if (!(qCLen > 0.) || !glueFiniteScalar(qCLen)) return;
    qCluster /= qCLen;

    float3 C = glue_com_load(root).xyz;
    float3 Crest = glue_rest_com_load(root).xyz;
    float3 rNext = glueRotate(qCluster, glue_rest_pos_load(id) - Crest);

    if (anchor >= 2u) {
        float3 pc = glue_phys_vcom_load(root).xyz;
        float3 vc = glue_vcom_load(root).xyz;
        float3 wc = glue_wcom_load(root).xyz;
        float4 dq = glueDeltaQuat(wc, dt);
        float3 pcNext = pc + vc * dt;
        float3 Cnext = pcNext + glueRotate(dq, C - pc);
        float3 pNext = Cnext + rNext;
        position_store(id, pNext);
        if (id != root) {
            float4 qNext = glueCompose(qCluster, glue_rest_rot_load(id));
            float qLen = length(qNext);
            if (qLen > 0. && glueFiniteScalar(qLen)) rotation_store(id, qNext / qLen);
        }
        velocity_store(id, vc + cross(wc, pNext - pcNext));
        angular_velocity_store(id, wc);
        return;
    }

    float3 Cnext = C + glue_vcom_load(root).xyz * dt;
    position_store(id, Cnext + rNext);
    if (id != root) {
        float4 qNext = glueCompose(qCluster, glue_rest_rot_load(id));
        float qLen = length(qNext);
        if (qLen > 0. && glueFiniteScalar(qLen)) rotation_store(id, qNext / qLen);
    }
    bool hadPush = glue_rest_com_load(root).w != 0.;
    float3 vFinal = hadPush ? glue_phys_vcom_load(root).xyz : glue_vcom_load(root).xyz;
    float3 wFinal = hadPush ? glue_phys_wcom_load(root).xyz : glue_wcom_load(root).xyz;
    velocity_store(id, vFinal + cross(wFinal, rNext));
    angular_velocity_store(id, wFinal);
}
