// View-dependent scattering energy belongs to the closure, independently of
// the integrator or the light proposal that consumes it.
import vork_constants;
import openpbr_core;
import dielectric_interface;
import closure;
import bsdf_microfacet;
import bsdf_film;
float3 integrate_surface_albedo<let long_film:bool, let allow_film:bool=true, let allow_sheet:bool=true, let unit_only:bool=false>(Closure c, float3 view, bool sheet, bool unit_fresnel) {
    var dielectric=c;dielectric.base_metalness=0.;
    let frame_=microfacet_frame(c);let a=microfacet_alpha(c);
    let v=mul(view,frame_);let no=max(v.z,.0001);
    let stretched=normalize(float3(a*v.xy,no));
    let t=dot(stretched.xy,stretched.xy)>0. ? normalize(float3(-stretched.y,stretched.x,0.)) : float3(1.,0.,0.);
    let b=cross(stretched,t);
    let g1=2.*no/(no+length(float3(a*v.xy,no)));
    var result=float3(0.);
    // Retain the complete ordered quadrature without expanding its Fresnel/film
    // graph once per sample in native device compilation.
    [loop] for (uint i=0u;i<REG_SURFACE_ALBEDO_SAMPLES;i++) {
        let u=(float(i)+.5)/float(REG_SURFACE_ALBEDO_SAMPLES);
        let phi=REG_TAU*float(reversebits(i)>>8u)*(1./16777216.);
        let x=sqrt(u)*cos(phi);var y=sqrt(u)*sin(phi);
        y=lerp(sqrt(max(1.-x*x,0.)),y,.5*(1.+stretched.z));
        let nh=x*t+y*b+sqrt(max(1.-x*x-y*y,0.))*stretched;
        let h=normalize(float3(a*nh.xy,max(nh.z,0.)));
        let light=reflect(-v,h);
        if (light.z>0.) {
            let world_light=mul(light,transpose(frame_));
            let cosine=max(dot(v,h),0.);
            let f=c.specular_color*(unit_only || unit_fresnel ? 1. : fresnel(cosine,dielectric_ior(c)));
            float3 reflected;
            if (unit_only) {
                reflected=f;
            } else if (!allow_film && !allow_sheet) {
                reflected=f;
            } else if (long_film) {
                FilmSpectrum unused={};
                let film=film_layer<false,true>(cosine,dielectric_ior(c),c.thin_film_ior,c.thin_film_thickness,unused,true);
                reflected=lerp(f,film*c.specular_color,c.thin_film_weight);
            } else if (unit_fresnel && !(allow_sheet && sheet)) {
                reflected=f;
            } else {
                float3 single;
                let use_sheet=(allow_sheet && sheet) || dielectric.geometry_thin_walled;
#ifdef VORK_INLINE_FIRST_GUIDES
                // Compute Surface and Metal strip DontInline anyway; inlining film_layer
                // here avoids repeated ptxas re-inlining of film_dielectric across the
                // quadrature loop while leaving SHADOW_SHADING_STAGE out of line.
                let r=dielectric_reflectance_inline(dielectric,cosine,use_sheet,single);
#else
                let r=dielectric_reflectance(dielectric,cosine,use_sheet,single);
#endif
                reflected=dielectric_reflection_tint(dielectric)*((allow_sheet && sheet) ? r : lerp(single,r,dielectric.transmission_weight));
            }
            result+=reflected*(4.*no*light.z*microfacet_visibility(c,view,world_light))/g1;
        }
    }
    return clamp(result/float(REG_SURFACE_ALBEDO_SAMPLES),float3(0.),float3(1.));
}

// Coat and unit-Fresnel directional albedos have no film, metal, or thin sheet.
float3 bare_directional_albedo<let unit_only:bool>(Closure c, float3 view) {
    return integrate_surface_albedo<false,false,false,unit_only>(c,view,false,unit_only);
}

#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
float3 surface_directional_albedo(Closure c, float3 view, bool sheet=false, bool unit_fresnel=false) {
#if defined(VORK_QUEUED_PATH) && !defined(VORK_NO_FILM) && !defined(VORK_METAL)
    // Duplicating this loop increases warm Surface cost on Metal.
    // The shortest propagating optical path is at grazing incidence. When
    // even that exceeds the direct integral's reach, every quadrature point
    // uses the same Fourier series on an opaque dielectric interface.
    if (!unit_fresnel && !sheet && !dielectric_specular_only(c)
        && !(c.geometry_thin_walled && c.transmission_weight>0.) && film_coverage(c)>0.) {
        let min_path=2000.*c.thin_film_thickness*sqrt(max(c.thin_film_ior*c.thin_film_ior-1.,0.));
        if (min_path>FILM_DIRECT_MAX_NM) return integrate_surface_albedo<true>(c,view,sheet,unit_fresnel);
    }
#endif
    return integrate_surface_albedo<false>(c,view,sheet,unit_fresnel);
}

// Scaled-primary-lobe multiscattering: sum the repeated Fresnel/escape
// geometric series (Kulla & Conty 2017), as in Cycles Principled GGX.
float3 transport_metal_fresnel_average(Closure c) {
    let f0=c.base_weight*c.base_color;let tint=metal_specular_color(c);let b=metal_edge_correction(f0,tint);
    if (any(b>float3(0.))) {
        // F82 clamps each angular value. Integrating the signed polynomial and
        // then clamping its mean loses positive grazing reflection in dark tints.
        var average=float3(0.);
        for (uint i=0u;i<REG_BRDF_ALBEDO_SIZE;i++) {
            let mu=(float(i)+.5)/float(REG_BRDF_ALBEDO_SIZE);
            average+=2.*mu*reflection_fresnel(c.base_color,c.base_weight,1.,1.,tint,mu,c.specular_ior)/float(REG_BRDF_ALBEDO_SIZE);
        }
        return clamp(average,float3(0.),float3(1.));
    }
    // 2∫ F82(mu)*mu dmu: Schlick and tint moments are 1/21 and 1/126.
    return clamp(f0+(1.-f0)/21.-b/126.,float3(0.),float3(1.));
}
float3 transport_metal_compensation(Closure c,float3 view,float2 moments,float average_energy) {
    if (c.base_metalness<=0. || c.specular_roughness==0.) {return float3(0.);}
    var energy=0.;
    if (c.specular_roughness_anisotropy==0.) {
        energy=moments.x+moments.y;
    } else {
        var unit=c;unit.base_metalness=0.;unit.specular_weight=1.;unit.specular_color=float3(1.);unit.thin_film_weight=0.;
        energy=bare_directional_albedo<true>(unit,view).x;
    }
    let missing=1./max(energy,1e-6)-1.;
    // Film-covered GGX uses the underlying F82 average.
    let average_fresnel=transport_metal_fresnel_average(c);
    return missing*average_fresnel*average_energy/max(1.-average_fresnel*(1.-average_energy),float3(1e-6));
}
