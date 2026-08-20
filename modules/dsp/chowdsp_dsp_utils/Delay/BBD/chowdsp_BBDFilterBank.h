#pragma once

namespace chowdsp
{
/**
 * Bucket-Bridage Device emulation, as derived by
 * Martin Holters and Julian Parker:
 * http://dafx2018.web.ua.pt/papers/DAFx2018_paper_12.pdf
 */
namespace BBD
{
    template <typename T>
    using SIMDScalar = xsimd::batch<T>;

    template <typename T>
    using SIMDComplex = xsimd::batch<std::complex<T>>;

    /**
 * Anti-aliasing/reconstruction filters used by JUNO-60 chorus.
 * Root/Pole analysis borrowed from the above paper.
 */
    namespace BBDFilterSpec
    {
        constexpr float inputFilterOriginalCutoff = 9900.0f;
        constexpr float outputFilterOriginalCutoff = 9500.0f;

        constexpr std::complex<float> iFiltRoot alignas (xsimd::default_arch::alignment())[] = {
            { -10329.2715f, -329.848f },
            { -10329.2715f, +329.848f },
            { 366.990557f, -1811.4318f },
            { 366.990557f, +1811.4318f }
        };

        constexpr std::complex<float> iFiltPole alignas (xsimd::default_arch::alignment())[] = {
            { -55482.0f, -25082.0f },
            { -55482.0f, +25082.0f },
            { -26292.0f, -59437.0f },
            { -26292.0f, +59437.0f }
        };

        constexpr std::complex<float> oFiltRoot alignas (xsimd::default_arch::alignment())[] = {
            { -11256.0f, -99566.0f },
            { -11256.0f, +99566.0f },
            { -13802.0f, -24606.0f },
            { -13802.0f, +24606.0f }
        };
        constexpr std::complex<float> oFiltPole alignas (xsimd::default_arch::alignment())[] = {
            { -51468.0f, -21437.0f },
            { -51468.0f, +21437.0f },
            { -26276.0f, -59699.0f },
            { -26276.0f, +59699.0f }
        };

        inline SIMDComplex<float> fast_complex_pow (SIMDScalar<float> angle, float b)
        {
            auto [sinAngle, cosAngle] = xsimd::sincos (angle * b);
            return { cosAngle, sinAngle };
        }
    } // namespace BBDFilterSpec

    // On at least one GCC 9.4.0/aarch64 target (Darkglass Anagram), xsimd's own
    // transcendental functions (exp/sin/cos/atan2) applied to a complex batch — or a
    // real-batch exp() + sincos() decomposition of the same computation — were confirmed
    // by on-device tracing to produce values wildly inconsistent with the same formula
    // computed by hand (e.g. a filter pole's magnitude landing around 3x too large,
    // identically across two filter banks with different pole constants/frequencies — not
    // plausible as ordinary float rounding error). A prior, separate investigation had
    // already ruled out ARM NEON-specific codegen specifically (forcing xsimd's scalar
    // fallback made no difference), which only rules out vectorization, not xsimd's own
    // math implementations regardless of dispatch path — consistent with this project's
    // RTNeural usage needing to switch its own math backend from xsimd to Eigen on this
    // exact platform for the same class of symptom. This helper bypasses xsimd's
    // transcendental functions entirely for the one computation that was confirmed wrong:
    // extract each of the 4 SIMD lanes to plain floats, compute exp(a+bi) =
    // exp(a)*(cos(b)+i*sin(b)) with plain std::exp/std::cos/std::sin (libm), then repack.
    // Basic batch arithmetic (+,-,*,/) is unaffected and stays on xsimd.
    inline SIMDComplex<float> stable_complex_exp (const SIMDComplex<float>& exponent) noexcept
    {
        alignas (32) float re[4] {}, im[4] {}, outRe[4] {}, outIm[4] {};
        exponent.real().store_unaligned (re);
        exponent.imag().store_unaligned (im);
        for (int i = 0; i < 4; ++i)
        {
            const float ea = std::exp (re[i]);
            outRe[i] = ea * std::cos (im[i]);
            outIm[i] = ea * std::sin (im[i]);
        }
        return SIMDComplex<float> { xsimd::load_unaligned (outRe), xsimd::load_unaligned (outIm) };
    }

    // Companion to stable_complex_exp() — bypasses xsimd::arg() (atan2-based) the same way,
    // for the same reason.
    inline SIMDScalar<float> stable_complex_arg (const SIMDComplex<float>& z) noexcept
    {
        alignas (32) float re[4] {}, im[4] {}, angle[4] {};
        z.real().store_unaligned (re);
        z.imag().store_unaligned (im);
        for (int i = 0; i < 4; ++i)
            angle[i] = std::atan2 (im[i], re[i]);
        return xsimd::load_unaligned (angle);
    }

    /** Filter bank for BBD signal input. */
    class InputFilterBank
    {
        using T = float; // We need SIMD size 4 (for now)
        using Complex4 = SIMDComplex<T>;

    public:
        explicit InputFilterBank (T sampleTime) : Ts (sampleTime)
        {
            roots = xsimd::load_aligned (BBDFilterSpec::iFiltRoot);
            poles = xsimd::load_aligned (BBDFilterSpec::iFiltPole);
        }

        inline void set_freq (float freq)
        {
            const float freqFactor = freq / BBDFilterSpec::inputFilterOriginalCutoff;
            root_corr = roots * freqFactor;
            pole_corr = stable_complex_exp (poles * (freqFactor * Ts));
            pole_corr_angle = stable_complex_arg (pole_corr);

            gCoef = root_corr * Ts;
        }

        inline void set_time (float tn) noexcept
        {
            Gcalc = gCoef * SIMDUtils::pow (pole_corr, SIMDScalar<float> (tn));
            // Gcalc is a real per-pole gain/residue coefficient (from gCoef), not a
            // unit-magnitude value — its magnitude right after this assignment is the
            // correct, physically-meaningful target that calcG() should hold it at
            // indefinitely (see calcG()'s comment).
            targetMag = xsimd::sqrt (xsimd::norm (Gcalc));
        }

        inline void set_delta (float delta) noexcept
        {
            Aplus = BBDFilterSpec::fast_complex_pow (pole_corr_angle, delta);
        }

        inline void calcG() noexcept
        {
            Gcalc = Aplus * Gcalc;

            // Aplus is a unit-magnitude complex rotation applied once per BBD clock tick
            // with no decay term, so in exact arithmetic |Gcalc| never changes from what
            // set_time() assigned it — only its phase rotates. float32 rounding error in
            // each multiply slowly drifts |Gcalc| away from that correct value; once it
            // drifts above, every subsequent multiply grows it further and the magnitude
            // diverges without bound (audible as a growing, high-pitched oscillation).
            // Renormalize every tick back to targetMag (NOT to 1.0 — Gcalc carries a real,
            // generally non-unit gain via gCoef; forcing |Gcalc|==1 discards that gain and
            // permanently corrupts this filter's frequency response instead of just fixing
            // the drift) so the magnitude can never wander in the first place, instead of
            // trying to detect and recover from divergence after the fact.
            const auto curMag = xsimd::sqrt (xsimd::norm (Gcalc));
            const auto scale = targetMag / curMag;
            Gcalc = Complex4 { Gcalc.real() * scale, Gcalc.imag() * scale };
        }

        inline void process (float u) noexcept
        {
            x = pole_corr * x + Complex4 { SIMDScalar<T> (u), SIMDScalar<T> (0) };
        }

        Complex4 x {};
        Complex4 Gcalc { SIMDScalar<T> (1), SIMDScalar<T> (0) };

    private:
        Complex4 roots {};
        Complex4 poles {};
        Complex4 root_corr {};
        Complex4 pole_corr {};
        xsimd::batch<T> pole_corr_angle {};

        Complex4 Aplus {};

        const T Ts;
        Complex4 gCoef {};
        SIMDScalar<T> targetMag { SIMDScalar<T> (1) };
    };

    /** Filter bank for BBD signal output. */
    class OutputFilterBank
    {
        using T = float; // We need SIMD size 4 (for now)
        using Complex4 = SIMDComplex<T>;

    public:
        explicit OutputFilterBank (float sampleTime) : Ts (sampleTime)
        {
            gCoef = xsimd::load_aligned (BBDFilterSpec::oFiltRoot) / xsimd::load_aligned (BBDFilterSpec::oFiltPole);
            poles = xsimd::load_aligned (BBDFilterSpec::oFiltPole);
        }

        [[nodiscard]] inline float calcH0() const noexcept { return -1.0f * xsimd::reduce_add (gCoef.real()); }

        inline void set_freq (float freq)
        {
            const float freqFactor = freq / BBDFilterSpec::outputFilterOriginalCutoff;
            pole_corr = stable_complex_exp (poles * (freqFactor * Ts));
            pole_corr_angle = stable_complex_arg (pole_corr);

            Amult = gCoef * pole_corr;
        }

        inline void set_time (float tn) noexcept
        {
            Gcalc = Amult * SIMDUtils::pow (pole_corr, 1.0f - tn);
            // Gcalc is a real per-pole gain/residue coefficient (from Amult = gCoef *
            // pole_corr), not a unit-magnitude value — its magnitude right after this
            // assignment is the correct, physically-meaningful target that calcG() should
            // hold it at indefinitely (see calcG()'s comment).
            targetMag = xsimd::sqrt (xsimd::norm (Gcalc));
        }

        inline void set_delta (float delta) noexcept { Aplus = BBDFilterSpec::fast_complex_pow (pole_corr_angle, -delta); }

        inline void calcG() noexcept
        {
            Gcalc = Aplus * Gcalc;

            // Aplus is a unit-magnitude complex rotation applied once per BBD clock tick
            // with no decay term, so in exact arithmetic |Gcalc| never changes from what
            // set_time() assigned it — only its phase rotates. float32 rounding error in
            // each multiply slowly drifts |Gcalc| away from that correct value; once it
            // drifts above, every subsequent multiply grows it further and the magnitude
            // diverges without bound (audible as a growing, high-pitched oscillation).
            // Renormalize every tick back to targetMag (NOT to 1.0 — Gcalc carries a real,
            // generally non-unit gain via Amult/gCoef; forcing |Gcalc|==1 discards that
            // gain and permanently corrupts this filter's frequency response instead of
            // just fixing the drift) so the magnitude can never wander in the first place,
            // instead of trying to detect and recover from divergence after the fact.
            const auto curMag = xsimd::sqrt (xsimd::norm (Gcalc));
            const auto scale = targetMag / curMag;
            Gcalc = Complex4 { Gcalc.real() * scale, Gcalc.imag() * scale };
        }

        inline void process (const Complex4& u) noexcept { x = pole_corr * x + u; }

        Complex4 x {};
        Complex4 Gcalc { SIMDScalar<T> (1), SIMDScalar<T> (0) };

    private:
        Complex4 gCoef {};
        Complex4 poles {};
        Complex4 pole_corr {};
        xsimd::batch<float> pole_corr_angle {};

        Complex4 Aplus {};

        const float Ts;
        Complex4 Amult {};
        SIMDScalar<T> targetMag { SIMDScalar<T> (1) };
    };
} // namespace BBD
} // namespace chowdsp
