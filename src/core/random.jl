# Random numbers without a state: Philox4x32-10 (J. K. Salmon et al., Parallel random numbers:
# as easy as 1, 2, 3, SC'11). The numbers depend on a counter and a key only, so they do not
# change with the backend, the number of threads or the order of the cells.

"The product of two 32-bit numbers as its upper and lower half."
@inline function wide_product(a::UInt32, b::UInt32)
    p = widemul(a, b)
    return (p >> 32) % UInt32, p % UInt32
end

"""
    philox(counter, key) -> NTuple{4,UInt32}

Four random words for a `counter` of four words and a `key` of two.
"""
@inline function philox(x::NTuple{4,UInt32}, k::NTuple{2,UInt32})
    for _ in 1:10
        h₀, l₀ = wide_product(0xD2511F53, x[1])
        h₁, l₁ = wide_product(0xCD9E8D57, x[3])
        x = (h₁ ⊻ x[2] ⊻ k[1], l₁, h₀ ⊻ x[4] ⊻ k[2], l₀)
        k = (k[1] + 0x9E3779B9, k[2] + 0xBB67AE85)
    end
    return x
end

"Two independent normal numbers from two random words (Box and Muller)."
@inline function normal_pair(a::UInt32, b::UInt32)
    r = sqrt(-2 * log((a + 0.5) / 2^32))
    s, c = sincos(2π * ((b + 0.5) / 2^32))
    return r * c, r * s
end

"""
    normals(seed, cell, step) -> NTuple{6,Float64}

Six independent normal numbers for one `cell` in one `step` of a run with the given `seed`.
"""
@inline function normals(seed::UInt64, cell, step)
    n = step % UInt64
    word(block) = philox((cell % UInt32, n % UInt32, (n >> 32) % UInt32, block), (seed % UInt32, (seed >> 32) % UInt32))
    a, b = word(0x00000000), word(0x00000001)
    return (normal_pair(a[1], a[2])..., normal_pair(a[3], a[4])..., normal_pair(b[1], b[2])...)
end
