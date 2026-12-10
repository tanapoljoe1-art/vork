// Spectral thin-film interference (Belcour & Barla 2017): the Airy
// multiple-reflection series, integrated in RGB through the Fourier transform
// of the renderer's observer. Thickness is µm, matching OpenPBR. Fresnel
// amplitudes retain s/p polarization and phase signs.
import vork_constants;
import vork_prelude;
import openpbr_core;
import dielectric_interface;
import closure;
#ifdef VORK_RASTER_FILM
import frame;
#endif
// The renderer's illuminated observer (spectral_response times
// spectral_illuminant) as nine Gaussians in wavenumber, three for each CIE
// channel X, Y and Z in that order, fitted in double precision to the exact
// cosine transform of that observer over 0-12 µm of optical path. Each term's
// transform is closed-form: w is its angular frequency per nm of optical
// path, v its Gaussian envelope per nm squared and amplitude its weight in
// its channel. Against a dense wavelength integral of the Airy reflectance
// this is about nine times more accurate than Belcour and Barla's
// equal-energy fit, at every substrate index, including the matched stack
// whose fringes reach zero reflectance; one observer serves every film.
struct FilmObserverTerm {float w;float v;float amplitude;};
static const FilmObserverTerm film_observer_terms[9]={
    FilmObserverTerm(0.0102849583,9.29866047e-08,0.0513519257),
    FilmObserverTerm(0.0109149848,1.63383675e-07,0.061869168),
    FilmObserverTerm(0.0140563549,1.94090831e-07,0.0269648741),
    FilmObserverTerm(0.0107411868,1.57156896e-07,0.0546555141),
    FilmObserverTerm(0.0116500979,1.58824984e-07,0.056569006),
    FilmObserverTerm(0.0117578682,5.07698495e-07,0.0362814345),
    FilmObserverTerm(0.0137335721,3.42203659e-07,0.0870591053),
    FilmObserverTerm(0.0144556605,6.22358792e-08,0.0329694363),
    FilmObserverTerm(0.0136958833,8.11938467e-08,0.0406024842)
};
// Linear Rec.709 rows from the fitted XYZ, scaled so the zero-path observer
// is white.
static const float3 film_observer_red=float3(21.9776397,-10.4252385,-3.38148836);
static const float3 film_observer_green=float3(-6.56740333,12.7145579,0.281295529);
static const float3 film_observer_blue=float3(0.377616525,-1.38301205,7.16590066);
// Harmonics of the Airy series. A round trip scales the next term by the
// product of the interface amplitudes, up to 0.7 at grazing incidence.
static const uint FILM_HARMONICS=3u;
// The observer at each harmonic of the optical path. It depends on the film
// path alone, not the substrate or polarization, so s/p and the effective RGB
// conductor interfaces share it. A reversed round trip adds pi per bounce,
// which only changes the sign of odd harmonics.
struct FilmSpectrum {float3 harmonic[FILM_HARMONICS];};
float3 film_observer_harmonics(float w,float v,float amplitude,float opd) {
    let g=exp(-v*opd*opd);
    // A vanished envelope contributes nothing, whatever a large-argument
    // cosine returns.
    let c1=g>0. ? cos(w*opd) : 1.;
    // cos(m x) by the Chebyshev recurrence and exp(-v m² x²) = g^(m²) by
    // multiplying in g^(2m-1).
    let g2=g*g;
    let c2=2.*c1*c1-1.;
    let c3=2.*c1*c2-c1;
    let e1=g*amplitude;
    let step2=g*g2;
    let e2=e1*step2;
    let e3=e2*(step2*g2);
    return float3(c1*e1,c2*e2,c3*e3);
}
float3 film_observer_rgb(float3 xyz) {
    return float3(dot(film_observer_red,xyz),dot(film_observer_green,xyz),dot(film_observer_blue,xyz));
}
// Keep the unrolled 9-term observer sum in one callable body so raster and
// secondary-ray shaders do not duplicate it across every lighting call site.
[noinline]
FilmSpectrum film_spectrum_at(float opd) {
    var x=float3(0.);var y=float3(0.);var z=float3(0.);
    // Unrolled, every term's constants are immediates.
    [ForceUnroll] for(uint j=0u;j<3u;j++) {
        let tx=film_observer_terms[j];
        let ty=film_observer_terms[3u+j];
        let tz=film_observer_terms[6u+j];
        x+=film_observer_harmonics(tx.w,tx.v,tx.amplitude,opd);
        y+=film_observer_harmonics(ty.w,ty.v,ty.amplitude,opd);
        z+=film_observer_harmonics(tz.w,tz.v,tz.amplitude,opd);
    }
    FilmSpectrum spectrum={{
        film_observer_rgb(float3(x.x,y.x,z.x)),
        film_observer_rgb(float3(x.y,y.y,z.y)),
        film_observer_rgb(float3(x.z,y.z,z.z)),
    }};
    return spectrum;
}
FilmSpectrum film_spectrum(float cosine,float film_ior,float thickness) {
    let c=clamp(cosine,0.,1.);let s2=max(1.-c*c,0.);
    let cf2=1.-s2/(film_ior*film_ior);
    FilmSpectrum spectrum={};
    if(cf2<=0.) return spectrum;
    return film_spectrum_at(2.*film_ior*thickness*1000.*sqrt(cf2));
}
// The optical path and the polarized amplitudes determine every harmonic.
// An opaque dielectric and each effective conductor channel use the same series.
struct FilmInterface {
    float2 r12;
    float2 r23;
    float2 intensity;
    float2 coefficient;
    float2 attenuation;
    bool2 reversed;
};
FilmInterface film_interface(float c,float eta,float film_ior,float cf,float cb) {
    FilmInterface f={};
    let r12=float2((c-film_ior*cf)/max(c+film_ior*cf,1e-20),(film_ior*c-cf)/max(film_ior*c+cf,1e-20));
    let r23=float2((film_ior*cf-eta*cb)/(film_ior*cf+eta*cb),(eta*cf-film_ior*cb)/(eta*cf+film_ior*cb));
    f.r12=r12;f.r23=r23;
    let R12=r12*r12;let R23=r23*r23;let product=min(R12*R23,.999999);
    let transmitted=1.-R12;let series=transmitted*transmitted*R23/(1.-product);
    f.intensity=R12+series;f.coefficient=series-transmitted;
    f.attenuation=sqrt(product);f.reversed=(-r12*r23)<0.;
    return f;
}
float3 film_series<let cached:bool>(FilmInterface f,float opd,FilmSpectrum spectrum) {
#ifndef VORK_RASTER_FILM
    if(vork_path_wavelength>0.) {
        // Airy reflectance for each polarization. Divide the squared modulus
        // of r12 + r23 exp(i phase) by that of 1 + r12 r23 exp(i phase).
        let phase=REG_TAU*(opd/vork_path_wavelength);
        let wave=float2(cos(phase),sin(phase));
        let product=f.r12*f.r23;
        let numerator=f.r12+f.r23*wave.x;
        let denominator=1.+product*wave.x;
        let imaginary=f.r23*wave.y;
        let imaginary_product=product*wave.y;
        let reflected=(numerator*numerator+imaginary*imaginary)
            /max(denominator*denominator+imaginary_product*imaginary_product,float2(1e-30));
        return float3(.5*(reflected.x+reflected.y));
    }
#endif
    var observers=spectrum;
    if(!cached) observers=film_spectrum_at(opd);
    var s=float3(f.intensity.x);var p=float3(f.intensity.y);
    var coefficient=f.coefficient;
    [ForceUnroll] for(uint i=0u;i<FILM_HARMONICS;i++) {
        let odd=i%2u==0u;
        let observer=observers.harmonic[i];
        coefficient*=f.attenuation;
        s+=2.*coefficient.x*(f.reversed.x && odd ? -observer : observer);
        p+=2.*coefficient.y*(f.reversed.y && odd ? -observer : observer);
    }
    // Average the polarizations before clipping: one can undershoot where
    // the other, and their mean, do not. Clip to the direct integral's range,
    // so the two agree where they blend.
    return saturate(.5*(s+p));
}
// Characteristic-matrix form of the Airy sum. For s/p use q and q/n²
// respectively as admittances, with q the normal wavevector in incident units.
// Multiplying out before dividing by q keeps the critical-angle limit finite.
float2 film_layer_power(float c,float eta,float cb,float film_ior,float q2,float kd) {
    let incident=float2(c);
    let q=sqrt(abs(q2));
    if(q2<=0.) {
        // Divide the characteristic matrix by cosh(phase). Use a decaying
        // exponential for sech and tanh, and the analytic limit for tanh/q.
        let phase=q==0. ? 0. : kd*q;
        let decay=exp(-phase);
        let sech=2.*decay/(1.+decay*decay);
        let small=phase<.02;
        let tanh_phase=(1.-decay*decay)/(1.+decay*decay);
        let off=small ? min(kd,REG_FP32_MAX)*(1.-phase*phase/3.) : tanh_phase/q;
        let substrate=float2(eta*cb,cb/eta);
        let admittance=max(incident,substrate);
        let lower=min(incident,substrate);
        let relative=lower/admittance;

        // The p admittance contains 1/n². Scale it against q*tanh(phase)
        // in square-root form to avoid forming the reciprocal of n².
        let root_wave=small ? q*sqrt(off) : sqrt(q)*sqrt(tanh_phase);
        let wave=root_wave/sqrt(admittance);
        let index=float2(1.,film_ior);
        let scale=max(max(index,wave),float2(1.17549435e-38));
        let index_ratio=index/scale;
        let wave_ratio=wave/scale;
        let weight=index_ratio*index_ratio;
        let inverse_off_scale=1./max(1.,off);
        let real=(1.-relative)*weight*inverse_off_scale;
        let imaginary=lower*index*index*min(off,1.)*weight+wave_ratio*wave_ratio*inverse_off_scale;
        let transmission=2.*sqrt(relative)*sech*weight*inverse_off_scale;
        let reflected=real*real+imaginary*imaginary;
        let total=reflected+transmission*transmission;
        // At extreme scales both powers can underflow in the mirror limit.
        let mirror=select(total==0.,float2(1.),float2(0.));
        return (reflected+mirror)/(total+mirror);
    }
    let eta2=eta*eta;
    let substrate=(eta*cb)*float2(1.,1./eta2);
    let scale=float2(1.,1./(film_ior*film_ior));
    let phase=kd*q;
    let diagonal=cos(phase);
    let off=phase<.0001 ? kd : sin(phase)/q;
    let real=(incident-substrate)*diagonal;
    let imaginary=(incident*substrate/scale-q2*scale)*off;
    let reflected=real*real+imaginary*imaginary;
    return reflected/(reflected+4.*incident*substrate);
}
// Normal wavevector squared. Keep the smaller square intact when the
// larger of the index and incident cosine approaches unity.
float film_normal_q2(float c,float index) {
    let hi=max(c,index);
    let lo=min(c,index);
    return lo*lo+(hi-1.)*(hi+1.);
}
#ifdef VORK_RASTER_FILM
// The matched Airy response depends on signed optical path and one gain per
// polarization. Factoring sin(phase)/phase (or sinh for an evanescent layer)
// out of the gain keeps both coordinates finite at the critical angle.
float3 film_matched_lookup(float c, float film_ior, float thickness_nm, float opd) {
    let n2 = film_ior * film_ior;
    let delta = (film_ior - 1.) * (film_ior + 1.);
    // (c² - q²*scale²)/scale for s and p, factored to cancel exactly at IOR 1.
    let sin2 = (1.-c)*(1.+c);
    let mismatch = abs(delta) * float2(1., abs(c*c*n2-sin2)/max(n2,1e-30));
    let reference_phase = REG_PI / REG_FILM_LUT_REFERENCE_NM;
    let phase = reference_phase * opd;
    let phase2 = phase * phase;
    // Normalize the evanescent gain by the first three terms of sinh(x)/x
    // at the reference wavelength. The smooth propagating scale tends to
    // |x| without a kink at one radian, and both scales equal one at zero.
    var gain_scale : float;
    var row : float;
    let zero_row = float(REG_FILM_LUT_ZERO_ROW);
    if(opd < 0.) {
        gain_scale = 1. + phase2*(REG_FILM_LUT_SINHC_QUADRATIC + phase2*REG_FILM_LUT_SINHC_QUARTIC);
        row = zero_row*(1. + opd/REG_FILM_LUT_EVANESCENT_LIMIT_NM);
    } else {
        gain_scale = rsqrt(1. + phase2);
        let blue = REG_FILM_LUT_BLUE_NM;
        let band = REG_FILM_LUT_RED_NM-blue;
        let blue_row = float(REG_FILM_LUT_BLUE_ROW);
        let red_row = float(REG_FILM_LUT_RED_ROW);
        row = zero_row + min(opd,blue)*((blue_row-zero_row)/blue)
            + clamp(opd-blue,0.,band)*((red_row-blue_row)/band)
            + max(0.,opd-REG_FILM_LUT_RED_NM)*
                ((float(REG_FILM_LUT_ROWS-1u)-red_row)/(REG_FILM_LUT_PROPAGATING_LIMIT_NM-REG_FILM_LUT_RED_NM));
    }
    let gain = mismatch * ((reference_phase * thickness_nm / c) * gain_scale);
    let u = 1. - 1. / (1. + gain);
    let y = (float(REG_BRDF_HEIGHT)+row+.5)/float(REG_BRDF_ATLAS_HEIGHT);
    let x = (u*float(REG_BRDF_SIZE-1u)+.5)/float(REG_BRDF_SIZE);
    let s = env_brdf.SampleLevel(env_sampler,float2(x.x,y),0.).rgb;
    let p = env_brdf.SampleLevel(env_sampler,float2(x.y,y),0.).rgb;
    return saturate(.5*(s+p));
}
#endif
// Short-path and evanescent films are integrated directly at 20 wavenumbers
// spaced evenly from 1/770 to 1/390 nm. The weights are the renderer's white
// (spectral_illuminant) seen through spectral_response with the
// wavelength-to-wavenumber Jacobian, each channel normalized to sum to one,
// generated in double precision from vork_spectrum.slang; the reference in
// shared_film_spectrum_matches_ordered_reference evaluates them directly.
static const float film_wavenumber_step=(1./390.-1./770.)/19.;
static const float3 film_wavenumber_observer[20]={
    float3(-1.00774604e-06,1.49743881e-06,-1.58171741e-07),float3(-8.9859036e-07,7.70156227e-05,-9.17156913e-06),
    float3(0.00305859358,0.000633771029,-0.00013787258),float3(0.0540673582,-0.00341078793,-0.00069338096),
    float3(0.264094868,-0.0255683838,-0.0023238505),float3(0.494971097,-0.0145924368,-0.00833065813),
    float3(0.413828907,0.0994708339,-0.0202570377),float3(0.159502856,0.226167822,-0.0298606506),
    float3(-0.0585860654,0.288454345,-0.0308302463),float3(-0.15641739,0.266159205,-0.0185641402),
    float3(-0.131191411,0.159003037,0.0130773633),float3(-0.0797229753,0.0739067102,0.0622507309),
    float3(-0.0373068234,0.0225947523,0.152668207),float3(-0.00654513041,-0.011132716,0.247942096),
    float3(0.0271662309,-0.0299175839,0.259117618),float3(0.0290264521,-0.0303833343,0.226231729),
    float3(0.0167494563,-0.0158537663,0.11101935),float3(0.00710154607,-0.00484948469,0.0294041574),
    float3(0.000698892171,-0.00077350595,0.00716283975),float3(-0.000494555544,1.30100939e-05,0.00213307637)
};
// The film's reflectance integrated directly over the 20 wavenumbers above.
// Each is exact, so at zero optical path every channel is the bare
// interface's Fresnel reflectance between the outside and the substrate.
float3 film_direct(float c,float eta,float cb,float film_ior,float q2,float thickness) {
    let kd=REG_TAU*1000.*thickness;
#ifndef VORK_RASTER_FILM
    if(vork_path_wavelength>0.) {
        let power=film_layer_power(c,eta,cb,film_ior,q2,kd/vork_path_wavelength);
        return float3(.5*(power.x+power.y));
    }
#endif
    var rgb=float3(0.);
    [loop] for(uint i=0u;i<20u;i++) {
        let power=film_layer_power(c,eta,cb,film_ior,q2,kd*(1./770.+film_wavenumber_step*float(i)));
        rgb+=film_wavenumber_observer[i]*(.5*(power.x+power.y));
    }
    return saturate(rgb);
}
// Share of the direct integral in a propagating film's response. The series
// stops after FILM_HARMONICS round trips; the rest scale with the round-trip
// amplitude |r12 r23| to the power FILM_HARMONICS+1 and add in phase while the
// optical path is short against a visible wavelength. Matched stacks at
// grazing incidence (amplitude 0.84 at cosine 0.05 for a 1.5 film in air) and
// low-index films near their critical angle approach unity there, and the
// series then cannot return to the bare interface as thickness goes to zero.
// Every film shorter than 45-100 nm of optical path is integrated directly,
// so a vanishing film leaves the substrate's own reflection; above 0.3
// amplitude the direct range extends to 180-400 nm, where the series still
// errs by up to 0.1. Longer paths keep the series: ordinary coatings
// (a 0.33 um film of index 1.38 has at least 627 nm) never pay the 20
// wavenumbers, which on coated metal cost four interfaces each. Against a
// dense wavelength integral the worst grazing error below 200 nm falls from
// 0.69 to 0.0014; at grazing incidence the series keeps up to 0.11 between 200 and
// 900 nm, as before. The weight is continuous in every input.
static const float FILM_DIRECT_MAX_NM = 400.;
float film_direct_weight(float opd,float2 attenuation) {
    let reach=100.+(FILM_DIRECT_MAX_NM-100.)*smoothstep(.15,.3,max(attenuation.x,attenuation.y));
    return 1.-smoothstep(.45*reach,reach,opd);
}
float3 film_layer<let cached:bool, let series_only:bool=false>(float cosine,float eta,float film_ior,float thickness,FilmSpectrum spectrum,bool dielectric) {
    let c=clamp(cosine,0.,1.);
    let s2=1.-c*c;
    let cb2=film_normal_q2(c,eta)/(eta*eta);
    if(cb2<=0. || c==0.) return float3(1.);
    let q2=film_ior*film_ior-s2;
    let cf=sqrt(max(1.-s2/(film_ior*film_ior),0.));
    let cb=sqrt(cb2);
    let opd=2.*film_ior*thickness*1000.*cf;
#ifdef VORK_RASTER_FILM
    let thickness_nm=thickness*1000.;
    var lookup_weight=0.;
    var lookup=float3(0.);
    // The atlas assumes equal external optical admittances. Fade it out
    // with their relative mismatch (the bare Fresnel amplitude), which
    // includes the rapid change near grazing and total internal reflection.
    let exit_q=eta*cb;
    let mismatch=max(abs(c-exit_q)/(c+exit_q),abs(eta*eta*c-exit_q)/(eta*eta*c+exit_q));
    let matched_weight=dielectric ? 1.-smoothstep(0.,.05,mismatch) : 0.;
    if(matched_weight>0.) {
        let matched_q2=film_normal_q2(c,film_ior);
        let matched_opd=sign(matched_q2)*sqrt(abs(matched_q2))*(2.*thickness_nm);
        lookup_weight=matched_weight*(1.-max(smoothstep(2700.,REG_FILM_LUT_PROPAGATING_LIMIT_NM,matched_opd),
                              smoothstep(440.,REG_FILM_LUT_EVANESCENT_LIMIT_NM,-matched_opd)));
        if(lookup_weight>0.) {
            lookup=film_matched_lookup(c,film_ior,thickness_nm,matched_opd);
            if(lookup_weight==1.) return lookup;
        }
    }
#endif
    // An evanescent film has no series; integrate it directly.
    let f=film_interface(c,eta,film_ior,cf,cb);
    if (series_only) return film_series<cached>(f,opd,spectrum);
    let direct=q2<=0. ? 1. : film_direct_weight(opd,f.attenuation);
    var rgb=float3(0.);
    if(direct>0.) rgb=film_direct(c,eta,cb,film_ior,q2,thickness);
    if(direct<1.) rgb=lerp(film_series<cached>(f,opd,spectrum),rgb,direct);
#ifdef VORK_RASTER_FILM
    let response=lerp(rgb,lookup,lookup_weight);
    return lerp(response,saturate(response),matched_weight);
#else
    return rgb;
#endif
}
#if defined(VORK_QUEUED_PATH) && defined(VORK_HIT_ATTRIBUTE_TABLE)
[noinline]
#endif
float3 film_dielectric(float cosine,float eta,float film_ior,float thickness) {
    FilmSpectrum unused={};
    return film_layer<false>(cosine,eta,film_ior,thickness,unused,true);
}

struct FilmReflectance {float3 dielectric;float3 metal;};
#if defined(VORK_QUEUED_PATH) && defined(VORK_HIT_ATTRIBUTE_TABLE)
[noinline]
#endif
FilmReflectance film_metal_interfaces(float cosine,float eta,float film_ior,float thickness,float3 metal_eta) {
    FilmSpectrum spectrum={};
#ifdef VORK_RASTER_FILM
    spectrum=film_spectrum(cosine,film_ior,thickness);
#else
    if(vork_path_wavelength<=0.) spectrum=film_spectrum(cosine,film_ior,thickness);
#endif
    FilmReflectance result={};
    [loop] for(uint i=0u;i<4u;i++) {
        let channel=i==0u ? 0u : i-1u;
        let reflectance=film_layer<true>(cosine,i==0u ? eta : metal_eta[channel],film_ior,thickness,spectrum,i==0u);
        if(i==0u) result.dielectric=reflectance;
        else result.metal[channel]=reflectance[channel];
    }
    return result;
}
float film_coverage(Closure c) {
#ifdef VORK_NO_FILM
    return 0.;
#else
    return c.thin_film_thickness>0. ? max(c.thin_film_weight,0.) : 0.;
#endif
}

float3 sheet_film_reflectance(Closure c,float3 film) {
    // With a matched substrate the film already spans both optical interfaces.
    // An index-mismatched sheet still has two coated faces separated by substrate.
    return dielectric_ior(c)==1. ? film : 2.*film/(1.+film);
}

// Fresnel endpoints for the glTF dielectric. Total internal reflection still
// owns the full energy of a ray that cannot refract into the next medium.
float3 gltf_dielectric_f0(Closure c,float eta) {
    let contrast=(eta-1.)/(eta+1.);
    return saturate(contrast*contrast*c.specular_color)*c.specular_weight;
}
float gltf_dielectric_grazing(Closure c,float eta) {
    return eta==1. ? 0. : c.specular_weight;
}
float3 gltf_dielectric_fresnel(Closure c,float cosine,float eta) {
    if (eta==1.) return float3(0.);
    if (eta<1.) {
        // Evaluate Schlick in the lower-index medium on either traversal.
        let transmitted_cosine_squared=1.-(1.-cosine*cosine)/(eta*eta);
        if (transmitted_cosine_squared<=0.) return float3(1.);
        cosine=sqrt(transmitted_cosine_squared);
    }
    return lerp(gltf_dielectric_f0(c,eta),float3(gltf_dielectric_grazing(c,eta)),pow(1.-saturate(cosine),5.));
}
float3 dielectric_reflection_tint(Closure c) {
    return dielectric_specular_only(c) ? float3(1.) : c.specular_color;
}
float3 dielectric_sheet_reflectance(float3 f) {return 2.*f/(1.+f);}

float3 coated_dielectric_reflectance(Closure c,float cosine,bool sheet,float3 film,out float3 single) {
    let eta=dielectric_ior(c);
    let bare=fresnel(cosine,eta);
    let gltf=dielectric_specular_only(c);
    single=gltf ? gltf_dielectric_fresnel(c,cosine,eta) : float3(bare);
    let uncoated=sheet ? dielectric_sheet_reflectance(single) : single;
#ifndef VORK_NO_FILM
    let coverage=film_coverage(c);
    if(coverage>0.) {
        if (gltf) film*=c.specular_weight;
        single=lerp(single,film,coverage);
        return sheet ? lerp(uncoated,sheet_film_reflectance(c,film),coverage) : single;
    }
#endif
    return uncoated;
}

float3 dielectric_reflectance_core<let inline_film:bool>(Closure c,float cosine,bool sheet,out float3 single) {
    float3 film=float3(0.);
#ifndef VORK_NO_FILM
    if (film_coverage(c)>0.) {
        if (inline_film) {
            FilmSpectrum unused={};
            film=film_layer<false>(cosine,dielectric_ior(c),c.thin_film_ior,c.thin_film_thickness,unused,true);
        } else {
            film=film_dielectric(cosine,dielectric_ior(c),c.thin_film_ior,c.thin_film_thickness);
        }
    }
#endif
    return coated_dielectric_reflectance(c,cosine,sheet,film,single);
}

float3 dielectric_reflectance(Closure c,float cosine,bool sheet,out float3 single) {
    return dielectric_reflectance_core<false>(c,cosine,sheet,single);
}

float3 dielectric_reflectance_inline(Closure c,float cosine,bool sheet,out float3 single) {
    return dielectric_reflectance_core<true>(c,cosine,sheet,single);
}

float3 dielectric_reflectance(Closure c,float cosine,bool sheet) {
    float3 single;
    return dielectric_reflectance(c,cosine,sheet,single);
}

#ifndef VORK_NO_FILM
FilmReflectance coated_conductor_film(Closure c,float cosine,float eta,float3 tint) {
    let base=c.base_weight*c.base_color;
    let root=sqrt(clamp(base,float3(0.),float3(.9999)));
    var film=film_metal_interfaces(cosine,eta,c.thin_film_ior,c.thin_film_thickness,(1.+root)/(1.-root));
    let mu=1.-cosine;
    let schlick=base+(1.-base)*pow(mu,5.);
    let tinted=max(schlick-metal_edge_correction(base,tint)*cosine*pow(mu,6.),float3(0.));
    film.metal*=tinted/max(schlick,float3(1e-20));
    return film;
}
#endif

// VORK_NO_FILM: the kernel's installed key proves no material has a thin film
// (variant.slang has_film), so every closure here has zero film weight and
// takes the branches below that return the unfilmed response. Saying so in
// source keeps the film spectra out of the compile from the start; the key's
// constant alone folds them only after they have been inlined everywhere.
float3 film_reflection(Closure c,float cosine,float3 original,out float3 dielectric_film) {
    dielectric_film=float3(0.);
#ifdef VORK_NO_FILM
    return original;
#else
    if(c.thin_film_weight<=0. || c.thin_film_thickness<=0.) return original;
    let eta=dielectric_ior(c);
    if(c.base_metalness<=0.) {
        dielectric_film=film_dielectric(cosine,eta,c.thin_film_ior,c.thin_film_thickness);
        return lerp(original,dielectric_film*c.specular_color,c.thin_film_weight);
    }
    let response=coated_conductor_film(c,cosine,eta,c.specular_color);
    dielectric_film=response.dielectric;
    let dielectric=dielectric_film*c.specular_color;
    return lerp(original,lerp(dielectric,c.specular_weight*response.metal,c.base_metalness),c.thin_film_weight);
#endif
}

float3 film_reflection(Closure c,float cosine,float3 original) {
    float3 dielectric;
    return film_reflection(c,cosine,original,dielectric);
}

float metal_specular_weight(Closure c) {
    return dielectric_specular_only(c) ? 1. : c.specular_weight;
}
float3 metal_specular_color(Closure c) {
    return dielectric_specular_only(c) ? float3(1.) : c.specular_color;
}

// The opaque dielectric and metal lobes keep their single-interface responses.
// Only the transmitting fraction needs the additional sheet response.
float3 surface_reflection(Closure c, float cosine, float3 metal_compensation=float3(0.)) {
    if (c.base_metalness<=0.) {
        float3 single;
        let sheet=dielectric_reflectance(c,cosine,c.geometry_thin_walled,single);
        return dielectric_reflection_tint(c)*lerp(single,sheet,c.transmission_weight);
    }
    let gltf=dielectric_specular_only(c);
    let tint=gltf ? float3(1.) : c.specular_color;
    let weight=gltf ? 1. : c.specular_weight;
    float3 dielectric_film=float3(0.);
    // A pure conductor has no dielectric contribution. Unit interface IOR
    // folds that unused part of the shared F82 evaluation to zero.
    var metal=reflection_fresnel_at_ior(c.base_color,c.base_weight,1.,1.,tint,cosine,1.);
#ifndef VORK_NO_FILM
    let coverage=film_coverage(c);
    if (coverage>0.) {
        let film=coated_conductor_film(c,cosine,dielectric_ior(c),tint);
        dielectric_film=film.dielectric;
        metal=lerp(metal,film.metal,coverage);
    }
#endif
    float3 single;
    let sheet=coated_dielectric_reflectance(c,cosine,c.geometry_thin_walled,dielectric_film,single);
    let conductor=weight*metal;
    var reflected=lerp(tint*lerp(single,sheet,c.transmission_weight),conductor,c.base_metalness);
    // Multiscattering scales the conductor lobe already evaluated here,
    // including its coating. The dielectric contribution stays independent.
    if (any(metal_compensation>float3(0.))) reflected+=c.base_metalness*metal_compensation*conductor;
    return reflected;
}
