import vork_constants;
import loop_bound;
import hit_geometry;
import implicit_scene;

// The mesh connection and continuation each run once. The field connection
// retries transparent roots of the selected descriptor along the same ray.
public struct GiEmitterWalk {
    public uint phase;
    public uint steps;
    public uint crossings;
    public float minimum;

    public static GiEmitterWalk begin(bool pilot,bool meshes,bool fields) {
        GiEmitterWalk walk={};
        walk.phase=pilot ? 2u : meshes ? 0u : fields ? 1u : 2u;
        return walk;
    }

    [mutating] public bool next(uint limit,bool fields,out uint current) {
        current=phase;
        if(phase>=3u) return false;
        if(steps>=limit) {loop_report(REG_LOOP_SITE_EMITTER_FIELD);return false;}
        if(phase==0u) phase=fields ? 1u : 2u;
        else if(phase==2u) phase=3u;
        steps++;
        return true;
    }

    [mutating] public bool visit_root<G:IHitGeometry>(G geometry,uint descriptor,bool found) {
        if(!found) return false;
        let limit=field_root_limit(geometry,descriptor);
        if(loop_exhausted(crossings,limit,REG_LOOP_SITE_EMITTER_FIELD)) return false;
        crossings++;
        return true;
    }

    [mutating] public void shade_root(float distance,bool rejected) {
        if(rejected) minimum=distance+REG_FP32_GAMMA7*max(1.,abs(distance));
        else phase=2u;
    }
}
