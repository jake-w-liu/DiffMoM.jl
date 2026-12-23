# OperatorMatrices.jl — Matrix functions of the operators that only define products
#
# The methods of LinearAlgebra and of the display work with single elements, which cost
# a complete product each or are not available.

const _ProductOperator = Union{
    ACAOperator, ACAAdjointOperator, MLFMAOperator, MLFMAAdjointOperator,
    MatrixFreeEFIEOperator, MatrixFreeEFIEAdjointOperator, MatrixFreeMagneticFieldOperator3D,
    MatrixFreeDielectricSIE3D, ImpedanceLoadedOperator, ImpedanceLoadedAdjointOperator,
    DDAOperator3D, DDAAdjointOperator3D, FFTDDAOperator3D, EMDDAOperator3D, FFTEMDDAOperator3D,
    PlanarUFFTOperator, PlanarConformalUFFTOperator, PlanarHybridUFFTOperator,
    FarFieldQMatrix, SumQMatrix, LocalMassMatrix}

const _ColumnMatrix = Union{StridedMatrix, Adjoint{<:Any,<:StridedMatrix},
                            Transpose{<:Any,<:StridedMatrix}}

# Products with several columns take one column after the other.
function LinearAlgebra.mul!(Y::AbstractMatrix, A::_ProductOperator, X::_ColumnMatrix,
                            alpha::Number, beta::Number)
    size(X, 1) == size(A, 2) && size(Y) == (size(A, 1), size(X, 2)) ||
        throw(DimensionMismatch(
            "a $(join(size(A), '×')) operator cannot multiply a $(join(size(X), '×')) " *
            "matrix into a $(join(size(Y), '×')) matrix"))
    source = Base.mightalias(Y, X) ? copy(X) : X
    for n in axes(X, 2)
        LinearAlgebra.mul!(view(Y, :, n), A, view(source, :, n), alpha, beta)
    end
    return Y
end

LinearAlgebra.dot(x::AbstractVector, A::_ProductOperator, y::AbstractVector) = dot(x, A * y)

const _OperatorWithoutElements = Union{
    MLFMAOperator, MLFMAAdjointOperator, ImpedanceLoadedOperator, ImpedanceLoadedAdjointOperator,
    PlanarUFFTOperator, PlanarConformalUFFTOperator, PlanarHybridUFFTOperator,
    _PlanarConformalProjection, _PlanarConformalMultiProjection,
    _PlanarConformalMaterialProjection, _BalancedDielectricSIE3D, _EquilibratedGMRESOperator}

# The display consists of the size and the name.
Base.show(io::IO, A::_OperatorWithoutElements) =
    print(io, size(A, 1), "×", size(A, 2), " ", nameof(typeof(A)))
Base.show(io::IO, ::MIME"text/plain", A::_OperatorWithoutElements) = show(io, A)

# A column is the product with a unit vector, and a dense copy takes one product for each.
function Base.getindex(A::_OperatorWithoutElements, ::Colon, n::Integer)
    unit = zeros(ComplexF64, size(A, 2))
    unit[n] = 1
    return A * unit
end
Base.Matrix{T}(A::_OperatorWithoutElements) where {T} =
    convert(Matrix{T}, A * Matrix{ComplexF64}(I, size(A, 2), size(A, 2)))
Base.Matrix(A::_OperatorWithoutElements) = Matrix{ComplexF64}(A)
