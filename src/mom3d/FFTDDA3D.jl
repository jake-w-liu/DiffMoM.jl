# FFTDDA3D.jl -- FFT-accelerated DDA matvecs on uniform Cartesian voxel grids

export FFTDDAKernel3D, FFTDDAOperator3D
export fft_dda_kernel_3d, fft_dda_operator_3d
export FFTEMDDAKernel3D, FFTEMDDAOperator3D
export fft_em_dda_kernel_3d, fft_em_dda_operator_3d

"""
    FFTDDAKernel3D

Fourier-space block Toeplitz embedding of the free-space DDA dyadic for a
uniform `VoxelGrid3D`. The last index of `kernel_hat` selects the components xx,
yy, zz, xy, xz and yz of the symmetric dyadic. The stored kernel excludes the
singular self offset and is multiplied by `interaction_scale`; the operator
divides induced dipoles by the same scale before convolution.
"""
struct FFTDDAKernel3D
    pad_dims::NTuple{3,Int}
    interaction_scale::Float64
    kernel_hat::Array{ComplexF64,4}
    component_scale::Float64
    FFTDDAKernel3D(pad_dims, interaction_scale, kernel_hat) = new(
        pad_dims, interaction_scale, kernel_hat,
        _fft_array_component_scale_3d(kernel_hat))
end

function _fft_array_component_scale_3d(values)
    scale = 0.0
    @inbounds for value in values
        component_scale = _complex_component_scale_3d(value)
        isfinite(component_scale) || return Inf
        scale = max(scale, component_scale)
    end
    return scale
end

"""
    FFTDDAOperator3D

FFT-accelerated coupled-dipole operator for a uniform `VoxelGrid3D`. It applies

    y = x - G * (alpha .* x)

with the self interaction excluded, matching `DDAOperator3D`.
"""
struct FFTDDAOperator3D{TEps<:AbstractVector,TAlpha<:AbstractVector,TPlans} <: AbstractMatrix{ComplexF64}
    grid::VoxelGrid3D
    k0::Float64
    eps_r::TEps
    alpha::TAlpha
    radiative_correction::Bool
    kernel::FFTDDAKernel3D
    qhat::Array{ComplexF64,4}
    work_lock::ReentrantLock
    plans::TPlans
end

# Planning belongs to operator construction, not every iterative matvec. The
# spatial dimensions transform all channels as one batched FFT, and ESTIMATE
# preserves the caller-supplied buffer during construction. The inverse plan is
# not normalized.
function _fft_dda_plans_3d(qhat)
    return (forward=FFTW.plan_fft!(qhat, (1, 2, 3)),
            inverse=FFTW.plan_bfft!(qhat, (1, 2, 3)))
end

function FFTDDAOperator3D{TEps,TAlpha}(
        grid, k0, eps_r, alpha, radiative_correction, kernel,
        qhat, work_lock) where {TEps<:AbstractVector,TAlpha<:AbstractVector}
    # Preserve the former typed inner constructor's field conversions before
    # creating native plans tied to the converted work array.
    grid = convert(VoxelGrid3D, grid)
    k0 = convert(Float64, k0)
    eps_r = convert(TEps, eps_r)
    alpha = convert(TAlpha, alpha)
    radiative_correction = convert(Bool, radiative_correction)
    kernel = convert(FFTDDAKernel3D, kernel)
    qhat = convert(Array{ComplexF64,4}, qhat)
    work_lock = convert(ReentrantLock, work_lock)
    plans = _fft_dda_plans_3d(qhat)
    return FFTDDAOperator3D{TEps,TAlpha,typeof(plans)}(
        grid, k0, eps_r, alpha, radiative_correction, kernel, qhat,
        work_lock, plans)
end

FFTDDAOperator3D(grid::VoxelGrid3D, k0::Float64,
                 eps_r::TEps, alpha::TAlpha, radiative_correction::Bool,
                 kernel::FFTDDAKernel3D, qhat::Array{ComplexF64,4},
                 work_lock::ReentrantLock=ReentrantLock()) where
                {TEps<:AbstractVector,TAlpha<:AbstractVector} =
    FFTDDAOperator3D{TEps,TAlpha}(grid, k0, eps_r, alpha,
                                 radiative_correction, kernel, qhat, work_lock)

"""
    FFTEMDDAKernel3D

Fourier-space block Toeplitz embedding of the coupled electric-magnetic DDA
interaction. The stored kernel maps induced `[q; m]` dipoles to scattered
`[E; H]` fields, excludes the singular self offset, and is multiplied by
`interaction_scale`; the operator applies the inverse scale to the dipoles. The
last index of `kernel_hat` selects the components xx, yy, zz, xy, xz and yz of
the dyadic `G` and the vectors `c` and `d` of `E = G q + c x m`, `H = G m + d x q`.
"""
struct FFTEMDDAKernel3D
    pad_dims::NTuple{3,Int}
    interaction_scale::Float64
    kernel_hat::Array{ComplexF64,4}
    eta0::Float64
    component_scale::Float64
    FFTEMDDAKernel3D(pad_dims, interaction_scale, kernel_hat, eta0) = new(
        pad_dims, interaction_scale, kernel_hat, eta0,
        _fft_array_component_scale_3d(kernel_hat))
end

FFTEMDDAKernel3D(pad_dims::NTuple{3,Int}, interaction_scale::Real,
                 kernel_hat::Array{ComplexF64,4}) =
    FFTEMDDAKernel3D(
        pad_dims, Float64(interaction_scale), kernel_hat, _ETA0_DDA)

"""
    FFTEMDDAOperator3D

FFT-accelerated coupled electric-magnetic DDA operator. It applies

    y = x - G_em * (alpha6 * x)

with the self interaction excluded, matching `EMDDAOperator3D`.
"""
struct FFTEMDDAOperator3D{TAlpha<:AbstractVector,TPlans} <: AbstractMatrix{ComplexF64}
    grid::VoxelGrid3D
    k0::Float64
    alpha::TAlpha
    radiative_correction::Bool
    kernel::FFTEMDDAKernel3D
    qhat::Array{ComplexF64,4}
    work_lock::ReentrantLock
    eta0::Float64
    plans::TPlans
end

function FFTEMDDAOperator3D{TAlpha}(
        grid, k0, alpha, radiative_correction, kernel,
        qhat, work_lock, eta0) where {TAlpha<:AbstractVector}
    grid = convert(VoxelGrid3D, grid)
    k0 = convert(Float64, k0)
    alpha = convert(TAlpha, alpha)
    radiative_correction = convert(Bool, radiative_correction)
    kernel = convert(FFTEMDDAKernel3D, kernel)
    qhat = convert(Array{ComplexF64,4}, qhat)
    work_lock = convert(ReentrantLock, work_lock)
    eta0 = convert(Float64, eta0)
    plans = _fft_dda_plans_3d(qhat)
    return FFTEMDDAOperator3D{TAlpha,typeof(plans)}(
        grid, k0, alpha, radiative_correction, kernel, qhat,
        work_lock, eta0, plans)
end

FFTEMDDAOperator3D(grid::VoxelGrid3D, k0::Float64,
                   alpha::TAlpha, radiative_correction::Bool,
                   kernel::FFTEMDDAKernel3D, qhat::Array{ComplexF64,4},
                   work_lock::ReentrantLock,
                   eta0::Float64) where {TAlpha<:AbstractVector} =
    FFTEMDDAOperator3D{TAlpha}(grid, k0, alpha, radiative_correction,
                               kernel, qhat, work_lock, eta0)

FFTEMDDAOperator3D(grid::VoxelGrid3D, k0::Real,
                   alpha::TAlpha, radiative_correction::Bool,
                   kernel::FFTEMDDAKernel3D, qhat::Array{ComplexF64,4}) where
                  {TAlpha<:AbstractVector} =
    FFTEMDDAOperator3D{TAlpha}(
        grid, Float64(k0), alpha, radiative_correction,
        kernel, qhat, ReentrantLock(), kernel.eta0)

function FFTEMDDAOperator3D(
        grid::VoxelGrid3D, k0::Real,
        alpha::TAlpha, radiative_correction::Bool,
        kernel::FFTEMDDAKernel3D, qhat::Array{ComplexF64,4},
        eta0::Real) where {TAlpha<:AbstractVector}
    eta = Float64(eta0)
    isfinite(eta) && eta > 0 ||
        throw(ArgumentError(
            "eta0 must be finite and positive, got $eta0."))
    eta == kernel.eta0 ||
        throw(ArgumentError(
            "FFT EM-DDA operator eta0 ($eta) must match " *
            "the kernel eta0 ($(kernel.eta0))."))
    return FFTEMDDAOperator3D{TAlpha}(
        grid, Float64(k0), alpha, radiative_correction,
        kernel, qhat, ReentrantLock(), eta)
end

FFTEMDDAOperator3D{TAlpha}(
        grid::VoxelGrid3D, k0::Real,
        alpha::TAlpha, radiative_correction::Bool,
        kernel::FFTEMDDAKernel3D, qhat::Array{ComplexF64,4},
        work_lock::ReentrantLock) where {TAlpha<:AbstractVector} =
    FFTEMDDAOperator3D{TAlpha}(
        grid, Float64(k0), alpha, radiative_correction,
        kernel, qhat, work_lock, kernel.eta0)

@inline _fft_dda_mod_index(offset::Int, nfft::Int) = mod(offset, nfft) + 1

# Components of the stored kernel and of the work array for 3 or 6 unknowns per
# voxel.
_fft_kernel_parts_3d(channels::Int) = channels == 3 ? 6 : 12

function _validated_fft_dda_storage_3d(
        grid::VoxelGrid3D,
        channels::Int,
        max_storage_bytes::Integer,
        label::AbstractString)
    # The convolution needs 2n - 1 points. Transforms of such a length are slow
    # if it is a prime number, so the next product of small primes is used.
    pad_dims = map((grid.nx, grid.ny, grid.nz)) do n
        nextprod((2, 3, 5, 7), Base.Checked.checked_sub(
            Base.Checked.checked_mul(2, n), 1))
    end
    storage_bytes = _checked_array_payload_bytes(
        ComplexF64, _fft_kernel_parts_3d(channels) + channels, pad_dims...;
        label="$label persistent arrays")
    _enforce_payload_limit(
        storage_bytes, max_storage_bytes,
        "$label persistent arrays", "max_storage_bytes")
    return pad_dims, storage_bytes
end

@inline function _fft_convolution_range_safe_3d(
        kernel_scale::Float64,
        transformed_dipole_scale::Float64,
        channels::Int,
        transform_size::Int)
    isfinite(kernel_scale) && isfinite(transformed_dipole_scale) ||
        return false
    (iszero(kernel_scale) || iszero(transformed_dipole_scale)) &&
        return true
    # A complex product needs at most two real products per component. The
    # channel reduction contributes `channels` terms and an unnormalized FFT
    # butterfly can transiently sum up to `transform_size` frequency values.
    factor = 2.0 * Float64(channels) * Float64(transform_size)
    isfinite(factor) || return false
    component_limit = floatmax(Float64) / factor
    return kernel_scale <= component_limit / transformed_dipole_scale
end

"""
Fourier transform of the interaction kernel, sampled at the offsets of two
voxels. `components(r)` returns the components of a symmetric dyadic, and
possibly those of two vectors, in the order of the stored kernel. Each of them
is even or odd along every axis, so one offset also gives its mirror images.
"""
function _fft_interaction_kernel_3d(
        components::F, grid::VoxelGrid3D, pad_dims::NTuple{3,Int},
        channels::Int) where {F}
    kernel = zeros(ComplexF64, pad_dims..., _fft_kernel_parts_3d(channels))
    for oz in 0:(grid.nz - 1), oy in 0:(grid.ny - 1), ox in 0:(grid.nx - 1)
        ox == oy == oz == 0 && continue
        values = components(Vec3(ox * grid.dx, oy * grid.dy, oz * grid.dz))
        for sz in (1, -1), sy in (1, -1), sx in (1, -1)
            index = _fft_dda_mod_index.((sx * ox, sy * oy, sz * oz), pad_dims)
            signs = (1, 1, 1, sx * sy, sx * sz, sy * sz, sx, sy, sz, sx, sy, sz)
            for part in eachindex(values)
                kernel[index..., part] = signs[part] * values[part]
            end
        end
    end
    return FFTW.fft!(kernel, (1, 2, 3))
end

@inline _dyadic_components_3d(G) =
    (G[1, 1], G[2, 2], G[3, 3], G[1, 2], G[1, 3], G[2, 3])

"""
    fft_dda_kernel_3d(grid, k0; max_storage_bytes=Sys.free_memory())

Compute the [`FFTDDAKernel3D`](@ref) of a voxel grid for the free-space
wavenumber `k0`. It does not depend on the material.
"""
function fft_dda_kernel_3d(
        grid::VoxelGrid3D, k0::Real;
        max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    k = _finite_positive_k0_3d(k0)
    interaction_scale = grid.volumes[1]
    pad_dims, _ = _validated_fft_dda_storage_3d(
        grid, 3, max_storage_bytes, "FFT DDA operator")
    kernel_hat = _fft_interaction_kernel_3d(grid, pad_dims, 3) do r
        _dyadic_components_3d(_electric_dipole_alpha_block_3d(
            r, Vec3(0.0, 0.0, 0.0), k, ComplexF64(interaction_scale)))
    end
    return FFTDDAKernel3D(pad_dims, interaction_scale, kernel_hat)
end

"""
    fft_dda_operator_3d(grid, k0, eps_r; radiative_correction=false)

Construct an FFT-accelerated DDA material operator for a uniform `VoxelGrid3D`.
The matvec matches `dda_operator_3d` while replacing the dense all-pairs sum by
a zero-padded block Toeplitz convolution over Cartesian grid offsets.
"""
function fft_dda_operator_3d(
        grid::VoxelGrid3D, k0::Real, eps_r;
        radiative_correction::Bool=false,
        max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    _validated_fft_dda_storage_3d(
        grid, 3, max_storage_bytes, "FFT DDA operator")
    k = _finite_positive_k0_3d(k0)
    epsv = _coerce_epsr_material_3d(eps_r, grid.nvoxels)
    alpha = _dda_polarizabilities_from_coerced(
        grid, k, epsv, radiative_correction)
    kernel = fft_dda_kernel_3d(
        grid, k; max_storage_bytes=max_storage_bytes)
    qhat = zeros(ComplexF64, kernel.pad_dims..., 3)
    return FFTDDAOperator3D(grid, k, epsv, alpha, radiative_correction, kernel, qhat)
end

Base.size(A::FFTDDAOperator3D) = (3 * A.grid.nvoxels, 3 * A.grid.nvoxels)
Base.eltype(::Type{<:FFTDDAOperator3D}) = ComplexF64
Base.eltype(::FFTDDAOperator3D) = ComplexF64

function Base.getindex(A::FFTDDAOperator3D, row::Int, col::Int)
    1 <= row <= size(A, 1) || throw(BoundsError(A, (row, col)))
    1 <= col <= size(A, 2) || throw(BoundsError(A, (row, col)))
    i = _dda_voxel(row)
    j = _dda_voxel(col)
    a = _dda_component(row)
    b = _dda_component(col)
    if i == j
        return a == b ? 1.0 + 0im : 0.0 + 0im
    end
    iszero(A.alpha[j]) && return 0.0 + 0im
    block = _electric_dipole_alpha_block_3d(
        A.grid.centers[i], A.grid.centers[j], A.k0, A.alpha[j])
    return -block[a, b]
end

@inline function _em_interaction_field_fft_3d(
    r::Vec3,
    k::Float64,
    b::Int,
    interaction_scale::Float64,
    eta0::Float64,
)
    origin = Vec3(0.0, 0.0, 0.0)
    scale = ComplexF64(interaction_scale)
    q = b <= 3 ? CVec3(ntuple(a -> a == b ? scale : 0.0 + 0im, 3)) :
        CVec3(0.0 + 0im, 0.0 + 0im, 0.0 + 0im)
    m = b > 3 ? CVec3(ntuple(a -> a == b - 3 ? scale : 0.0 + 0im, 3)) :
        CVec3(0.0 + 0im, 0.0 + 0im, 0.0 + 0im)
    return _em_interaction_apply_3d(r, origin, k, q, m, eta0)
end

"""
    fft_em_dda_kernel_3d(grid, k0; eta0=376.730313668,
                         max_storage_bytes=Sys.free_memory())

Compute the [`FFTEMDDAKernel3D`](@ref) of a voxel grid for the free-space
wavenumber `k0` and impedance `eta0`. It does not depend on the material.
"""
function fft_em_dda_kernel_3d(
        grid::VoxelGrid3D, k0::Real;
        eta0::Real=_ETA0_DDA,
        max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    k = _finite_positive_k0_3d(k0)
    eta = _finite_positive_real_3d(eta0, "eta0")
    interaction_scale = grid.volumes[1]
    pad_dims, _ = _validated_fft_dda_storage_3d(
        grid, 6, max_storage_bytes, "FFT EM-DDA operator")
    kernel_hat = _fft_interaction_kernel_3d(grid, pad_dims, 6) do r
        # Column b holds the fields of the b-th unit dipole.
        columns = ntuple(b -> _em_interaction_field_fft_3d(
            r, k, b, interaction_scale, eta), Val(6))
        E, H = hcat(first.(columns)...), hcat(last.(columns)...)
        (_dyadic_components_3d(E)..., E[3, 5], E[1, 6], E[2, 4],
         H[3, 2], H[1, 3], H[2, 1])
    end
    return FFTEMDDAKernel3D(pad_dims, interaction_scale, kernel_hat, eta)
end

"""
    fft_em_dda_operator_3d(grid, k0, eps_r, mu_r; radiative_correction=false)

Construct an FFT-accelerated coupled electric-magnetic DDA operator for a
uniform `VoxelGrid3D`.
"""
function fft_em_dda_operator_3d(
        grid::VoxelGrid3D, k0::Real, eps_r, mu_r;
        radiative_correction::Bool=false,
        max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    _validated_fft_dda_storage_3d(
        grid, 6, max_storage_bytes, "FFT EM-DDA operator")
    k = _finite_positive_k0_3d(k0)
    alpha = em_dda_polarizabilities(
        grid, k, eps_r, mu_r;
        radiative_correction=radiative_correction,
    )
    kernel = fft_em_dda_kernel_3d(
        grid, k; max_storage_bytes=max_storage_bytes)
    qhat = zeros(ComplexF64, kernel.pad_dims..., 6)
    return FFTEMDDAOperator3D(grid, k, alpha, radiative_correction, kernel, qhat)
end

function fft_em_dda_operator_3d(
        grid::VoxelGrid3D, k0::Real, alpha6;
        radiative_correction::Bool=false,
        max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    _validated_fft_dda_storage_3d(
        grid, 6, max_storage_bytes, "FFT EM-DDA operator")
    k = _finite_positive_k0_3d(k0)
    alpha = em_dda_polarizabilities(
        grid, k, alpha6;
        radiative_correction=radiative_correction,
    )
    kernel = fft_em_dda_kernel_3d(
        grid, k; max_storage_bytes=max_storage_bytes)
    qhat = zeros(ComplexF64, kernel.pad_dims..., 6)
    return FFTEMDDAOperator3D(grid, k, alpha, radiative_correction, kernel, qhat)
end

function fft_em_dda_operator_3d(grid::VoxelGrid3D, k0::Real,
                                material::Union{BianisotropicMaterial3D,
                                                AbstractVector{<:BianisotropicMaterial3D}};
                                radiative_correction::Bool=false,
                                eta0::Real=_ETA0_DDA,
                                max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    _validated_fft_dda_storage_3d(
        grid, 6, max_storage_bytes, "FFT EM-DDA operator")
    k = _finite_positive_k0_3d(k0)
    eta = _finite_positive_real_3d(eta0, "eta0")
    alpha = em_dda_polarizabilities(
        grid, k, material;
        radiative_correction=radiative_correction,
        eta0=eta,
    )
    kernel = fft_em_dda_kernel_3d(
        grid, k; eta0=eta, max_storage_bytes=max_storage_bytes)
    qhat = zeros(ComplexF64, kernel.pad_dims..., 6)
    return FFTEMDDAOperator3D(
        grid, k, alpha, radiative_correction, kernel, qhat, eta)
end

Base.size(A::FFTEMDDAOperator3D) = (6 * A.grid.nvoxels, 6 * A.grid.nvoxels)
Base.eltype(::Type{<:FFTEMDDAOperator3D}) = ComplexF64
Base.eltype(::FFTEMDDAOperator3D) = ComplexF64

function Base.getindex(A::FFTEMDDAOperator3D, row::Int, col::Int)
    1 <= row <= size(A, 1) || throw(BoundsError(A, (row, col)))
    1 <= col <= size(A, 2) || throw(BoundsError(A, (row, col)))
    i = _em_voxel(row)
    j = _em_voxel(col)
    a = _em_component(row)
    b = _em_component(col)
    if i == j
        return a == b ? 1.0 + 0im : 0.0 + 0im
    end
    alphaj = A.alpha[j]
    iszero(alphaj) && return 0.0 + 0im
    basis = _CVec6DDA(ntuple(c -> c == b ? 1.0 + 0im : 0.0 + 0im, 6))
    q, m = _split_em_field(alphaj * basis)
    E, H = _em_interaction_apply_3d(A.grid.centers[i], A.grid.centers[j],
                                    A.k0, q, m, A.eta0)
    return -(a <= 3 ? E[a] : H[a - 3])
end

@inline _grid_vector_3d(values, point::Int, stride::Int, first::Int) =
    CVec3(ntuple(c -> @inbounds(values[point + (first + c - 2) * stride]), Val(3)))

@inline function _store_grid_vector_3d!(values, vector, point::Int, stride::Int, first::Int)
    @inbounds for c in 1:3
        values[point + (first + c - 2) * stride] = vector[c]
    end
end

@inline function _grid_dyadic_3d(kernel, point::Int, stride::Int)
    xx, yy, zz = _grid_vector_3d(kernel, point, stride, 1)
    xy, xz, yz = _grid_vector_3d(kernel, point, stride, 4)
    return _CMat3DDA((xx, xy, xz, xy, yy, yz, xz, yz, zz))
end

# Replaces the transformed dipoles by the transformed fields, divided by the
# number of points in place of the inverse plan.
function _apply_fft_kernel_3d!(fields::Array{ComplexF64,4}, kernel::FFTDDAKernel3D)
    parts = kernel.kernel_hat
    points = prod(kernel.pad_dims)
    for i in 1:points
        dipole = _grid_vector_3d(fields, i, points, 1) / points
        _store_grid_vector_3d!(
            fields, _grid_dyadic_3d(parts, i, points) * dipole, i, points, 1)
    end
    return fields
end

function _apply_fft_kernel_3d!(fields::Array{ComplexF64,4}, kernel::FFTEMDDAKernel3D)
    parts = kernel.kernel_hat
    points = prod(kernel.pad_dims)
    for i in 1:points
        q = _grid_vector_3d(fields, i, points, 1) / points
        m = _grid_vector_3d(fields, i, points, 4) / points
        G = _grid_dyadic_3d(parts, i, points)
        c = _grid_vector_3d(parts, i, points, 7)
        d = _grid_vector_3d(parts, i, points, 10)
        _store_grid_vector_3d!(fields, G * q + cross(c, m), i, points, 1)
        _store_grid_vector_3d!(fields, G * m + cross(d, q), i, points, 4)
    end
    return fields
end

const _FFTOperator3D = Union{FFTDDAOperator3D,FFTEMDDAOperator3D}
const _FFTAdjoint3D = Adjoint{ComplexF64,<:FFTDDAOperator3D}
_fft_operator_3d(A::_FFTOperator3D) = A
_fft_operator_3d(A::_FFTAdjoint3D) = parent(A)

_voxel_points_3d(grid::VoxelGrid3D) = CartesianIndices((grid.nx, grid.ny, grid.nz))

# Leaves the fields of the dipoles `dipole(voxel)`, which are divided by the
# interaction scale, in the work array. Returns false if numbers leave the range
# in which the transforms are safe.
function _fft_dipole_fields_3d!(dipole::F, A::_FFTOperator3D) where {F}
    qhat = A.qhat
    fill!(qhat, 0.0 + 0.0im)
    try
        for (voxel, point) in enumerate(_voxel_points_3d(A.grid))
            moment = dipole(voxel)
            for channel in eachindex(moment)
                qhat[point, channel] = moment[channel]
            end
        end
    catch err
        err isa OverflowError || rethrow()
        return false
    end
    mul!(qhat, A.plans.forward, qhat)
    _fft_convolution_range_safe_3d(
        A.kernel.component_scale, _fft_array_component_scale_3d(qhat),
        size(qhat, 4), prod(A.kernel.pad_dims)) || return false
    _apply_fft_kernel_3d!(qhat, A.kernel)
    mul!(qhat, A.plans.inverse, qhat)
    return true
end

_fft_interaction_3d!(A::FFTDDAOperator3D, x) = _fft_dipole_fields_3d!(A) do voxel
    _scaled_alpha_apply_3d(
        A.alpha[voxel], _read_field_component(x, voxel),
        A.kernel.interaction_scale, "scaled FFT DDA dipole", voxel, Val(true))
end

_fft_interaction_3d!(A::FFTEMDDAOperator3D, x) = _fft_dipole_fields_3d!(A) do voxel
    _scaled_alpha_apply_3d(
        A.alpha[voxel], _read_em_field6(x, voxel),
        A.kernel.interaction_scale, "scaled FFT EM-DDA dipole", voxel, Val(true))
end

# The interaction G is symmetric, so G' * x = conj(G * conj(x)). The voxel at
# `point` receives this field multiplied by the interaction scale.
_fft_adjoint_interaction_3d!(A::FFTDDAOperator3D, x) =
    _fft_dipole_fields_3d!(voxel -> conj(_read_field_component(x, voxel)), A)
_fft_adjoint_field_3d(A::FFTDDAOperator3D, point) =
    CVec3(ntuple(channel -> conj(A.qhat[point, channel]), Val(3)))

# A' * x = x - alpha' * G' * x
function _fft_interaction_3d!(adjoint_A::_FFTAdjoint3D, x)
    A = parent(adjoint_A)
    _fft_adjoint_interaction_3d!(A, x) || return false
    try
        for (voxel, point) in enumerate(_voxel_points_3d(A.grid))
            moment = _scaled_alpha_apply_3d(
                adjoint(A.alpha[voxel]), _fft_adjoint_field_3d(A, point),
                A.kernel.interaction_scale, "scaled FFT DDA adjoint moment",
                voxel, Val(true))
            for channel in eachindex(moment)
                A.qhat[point, channel] = moment[channel]
            end
        end
    catch err
        err isa OverflowError || rethrow()
        return false
    end
    return true
end

# Fields sum_i G_ij' * x_i at all voxels j by FFT, or `nothing` if the operator
# or the range of the numbers does not allow it.
_fft_adjoint_fields_3d(::AbstractMatrix, x) = nothing
function _fft_adjoint_fields_3d(A::FFTDDAOperator3D, x)
    lock(A.work_lock)
    try
        _fft_adjoint_interaction_3d!(A, x) || return nothing
        return [_fft_adjoint_field_3d(A, point) / A.kernel.interaction_scale
                for point in vec(_voxel_points_3d(A.grid))]
    finally
        unlock(A.work_lock)
    end
end

_direct_operator_3d(A::_FFTAdjoint3D) = adjoint(_direct_operator_3d(parent(A)))
_direct_operator_3d(A::FFTDDAOperator3D) =
    DDAOperator3D(A.grid, A.k0, A.eps_r, A.alpha, A.radiative_correction)
_direct_operator_3d(A::FFTEMDDAOperator3D) =
    EMDDAOperator3D(A.grid, A.k0, A.alpha, A.radiative_correction, A.eta0)

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            A::Union{_FFTOperator3D,_FFTAdjoint3D},
                            x::AbstractVector{ComplexF64},
                            alpha_scale::Number,
                            beta_scale::Number)
    length(x) == size(A, 2) || throw(DimensionMismatch("x length must be $(size(A, 2))."))
    length(y) == size(A, 1) || throw(DimensionMismatch("y length must be $(size(A, 1))."))

    if iszero(alpha_scale)
        return _dda_scale_output_only_3d!(y, beta_scale)
    end

    xread = Base.mightalias(y, x) ? copy(x) : x
    overwrite = iszero(beta_scale)
    operator = _fft_operator_3d(A)
    lock(operator.work_lock)
    try
        if _fft_interaction_3d!(A, xread)
            fields = operator.qhat
            channels = size(fields, 4)
            points = _voxel_points_3d(operator.grid)
            for channel in 1:channels, (voxel, point) in enumerate(points)
                row = channels * (voxel - 1) + channel
                y[row] = _dda_scaled_output_3d(
                    xread[row] - fields[point, channel], y[row],
                    alpha_scale, beta_scale, overwrite, row)
            end
            return y
        end
    finally
        unlock(operator.work_lock)
    end
    return LinearAlgebra.mul!(
        y, _direct_operator_3d(A), xread, alpha_scale, beta_scale)
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::Union{_FFTOperator3D,_FFTAdjoint3D},
                   x::AbstractVector{ComplexF64}) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))
