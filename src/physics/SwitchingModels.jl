# Runtime-selectable all-optical switching model helpers. These functions are kept
# allocation-free and branch-light because they are called inside KA/CUDA kernels.

const SWITCHING_MODEL_FORCED = Int32(1)
const SWITCHING_MODEL_PHYSICAL = Int32(2)
const SWITCHING_MODEL_PHYSICAL_CALIBRATED = Int32(3)

const STOCHASTIC_NOISE_OFF = Int32(0)
const STOCHASTIC_NOISE_ON = Int32(1)

const INITIAL_MAG_EQUILIBRIUM = Int32(1)
const INITIAL_MAG_ZERO = Int32(2)
const INITIAL_MAG_UP = Int32(3)
const INITIAL_MAG_DOWN = Int32(4)

const THERMAL_FIELD_CLAMP_T = 250.0

const CALIB_LATCH_UNSET = 0.0
const CALIB_LATCH_HOT_W_MIN = 0.5
const CALIB_LATCH_TM_QUENCH_MAX = 0.25
const CALIB_LATCH_TM_TO_RE_RATIO = 0.35
const CALIB_LATCH_RE_MEMORY_MIN = 0.30

function switching_model_id(model::Symbol)
    model === :forced && return SWITCHING_MODEL_FORCED
    model === :physical && return SWITCHING_MODEL_PHYSICAL
    (model === :physical_calibrated || model === :calibrated) && return SWITCHING_MODEL_PHYSICAL_CALIBRATED
    throw(ArgumentError("switching_model must be :forced, :physical, or :physical_calibrated"))
end

function initial_magnetization_id(mode::Symbol)
    mode === :equilibrium && return INITIAL_MAG_EQUILIBRIUM
    mode === :zero && return INITIAL_MAG_ZERO
    mode === :up && return INITIAL_MAG_UP
    mode === :down && return INITIAL_MAG_DOWN
    throw(ArgumentError("initial_magnetization must be :equilibrium, :zero, :up, or :down"))
end

@inline function hot_electron_drive(te, gd::FerrimagnetParameters)
    if te <= gd.T_Curie
        return 0.0
    end
    on = 0.5 * (1.0 + tanh((Float64(te) - gd.T_Curie) / 120.0))
    off = 0.5 * (1.0 - tanh((Float64(te) - 2200.0) / 350.0))
    return clamp(on * off, 0.0, 1.0)
end

@inline function exchange_scatter_angular_momentum(mTM, mRE, rate, mu_TM, mu_RE, dt)
    delta_L = mu_TM * mTM + mu_RE * mRE
    step = rate * dt * delta_L
    return mTM + step / mu_TM, mRE - step / mu_RE
end

@inline hex_decouple_scale(te, gd::FerrimagnetParameters) =
    1.0 - hot_weight(te, 0.92 * gd.T_Curie, 1.0 / 40.0)

@inline function finite_clamp(x, lo, hi)
    return isfinite(x) ? clamp(x, lo, hi) : 0.0
end

@inline function thermal_field_sigma(alpha, T, Ms, mu_floor, V_cell, dt, gamma_gyro, kb)
    cell_moment = max(Ms * max(V_cell, 1.0e-30), mu_floor)
    denom = max(gamma_gyro * cell_moment * max(dt, 1.0e-30), 1.0e-300)
    arg = 2.0 * alpha * kb * max(T, 1.0) / denom
    return sqrt(max(arg, 0.0))
end
