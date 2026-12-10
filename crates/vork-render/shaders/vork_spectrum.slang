// CIE approximation: Wyman, Sloan and Shirley, JCGT 2(2), 2013, eq. 4.
// https://jcgt.org/published/0002/02/01/ (formula implementation, no bundled code).
import vork_constants;
__exported import vork_spectral_basis;
float spectral_gaussian(float nm,float center,float left,float right) {let t=(nm-center)*(nm<center ? left : right);return exp(-.5*t*t);}
float3 spectral_xyz(float nm) {
    return float3(1.056*spectral_gaussian(nm,599.8,.0264,.0323)+.362*spectral_gaussian(nm,442.,.0624,.0374)-.065*spectral_gaussian(nm,501.1,.049,.0382),
    .821*spectral_gaussian(nm,568.8,.0213,.0247)+.286*spectral_gaussian(nm,530.9,.0613,.0322),
    1.217*spectral_gaussian(nm,437.,.0845,.0278)+.681*spectral_gaussian(nm,459.,.0385,.0725));
}
public float3 spectral_response(float nm) {
    let xyz=spectral_xyz(nm);
    // Analytic CIE 1931 fit, linear Rec.709. Never clamp negative matching lobes.
    return float3(dot(xyz,float3(3.2406,-1.5372,-.4986)),dot(xyz,float3(-.9689,1.8758,.0415)),dot(xyz,float3(.0557,-.204,1.057)))*REG_SPECTRAL_SPAN_NM/106.85/float3(1.03996270,.98474418,1.03404348);
}
public float spectral_illuminant(float nm) {
    if(nm<=0.) return 0.;
    return 2.82020563/(pow(nm*.001,5.)*(exp(14387.76877/(nm*.001*6504.))-1.));
}
// Flat-top visible-wavelength importance distribution on [380, 780] nm.
// Concentrates 95.5% of samples in the visible core [410, 675] nm while keeping
// exact unbiased coverage of the low-sensitivity UV/IR tails without tail spikes.
public float spectral_visible_wavelength(float u) {
    let t=saturate(u);
    let max_nm=REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM;
    if(t<0.02) return REG_SPECTRAL_MIN_NM+(t/0.02)*(410.-REG_SPECTRAL_MIN_NM);
    if(t<=0.975) return 410.+((t-0.02)/0.955)*265.;
    return 675.+((t-0.975)/0.025)*(max_nm-675.);
}
public float spectral_visible_weight(float nm) {
    let max_nm=REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM;
    if(nm<410.) return ((410.-REG_SPECTRAL_MIN_NM)/REG_SPECTRAL_SPAN_NM)/0.02;
    if(nm<=675.) return (265./REG_SPECTRAL_SPAN_NM)/0.955;
    return ((max_nm-675.)/REG_SPECTRAL_SPAN_NM)/0.025;
}
public float3 spectral_value(float3 rgb,float nm,bool emission) {
    return float3(dot(max(rgb,float3(0.)),spectral_basis(nm))*(emission ? spectral_illuminant(nm) : 1.));
}
// OpenPBR 1.1: Cauchy dispersion at the Fraunhofer d/F/C lines, nm.
public float spectral_ior(float n,float nm,float scale,float abbe) {
    if(nm<=0. || scale<=0.) return n;
    let b=(n-1.)*scale/abbe/(1./(486.13*486.13)-1./(656.27*656.27));
    return n+b*(1./(nm*nm)-1./(587.56*587.56));
}
