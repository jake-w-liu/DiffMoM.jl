using LinearAlgebra
using SparseArrays
using StaticArrays
using Statistics
using Random
using Test
using Aqua
using SpecialFunctions: erfc, sphericalbesselj, sphericalbessely
using ExplicitImports: check_all_explicit_imports_are_public,
                       check_all_explicit_imports_via_owners,
                       check_all_qualified_accesses_are_public,
                       check_all_qualified_accesses_via_owners,
                       check_no_implicit_imports,
                       check_no_self_qualified_accesses,
                       check_no_stale_explicit_imports,
                       improper_qualified_accesses
using CSV
using DataFrames
using DiffMoM

Aqua.test_all(DiffMoM)

# Reviewed non-public implementation boundaries; new names fail this gate.
# EzXML 1.2.3 documents StreamReader/XMLError as public but does not export them.
const _NONPUBLIC_QUALIFIED_ACCESS_ALLOWLIST = (
    :AbstractSparseMatrixCSC, :CHOLMOD, :IEEEFloat, :ILUFactorization,
    :RefValue, :StreamReader, :UMFPACK, :XMLError, :checked_add, :checked_mul,
    :decompose, :gecon!, :mightalias, :promote_op, :setindex, :symbolic,
)
const _PUBLIC_SINCE_JULIA_1_14 = (:AbstractSparseMatrixCSC, :decompose)

@test check_no_implicit_imports(DiffMoM) === nothing
@test check_no_stale_explicit_imports(DiffMoM) === nothing
@test check_all_explicit_imports_via_owners(DiffMoM) === nothing
@test check_all_explicit_imports_are_public(DiffMoM) === nothing
@test check_all_qualified_accesses_via_owners(DiffMoM) === nothing
@test check_no_self_qualified_accesses(DiffMoM) === nothing
@test check_all_qualified_accesses_are_public(
    DiffMoM; ignore=_NONPUBLIC_QUALIFIED_ACCESS_ALLOWLIST) === nothing

nonpublic_qualified_accesses = Set(
    access.name
    for (_, accesses) in improper_qualified_accesses(DiffMoM)
    for access in accesses
    if !access.public_access
)
@test nonpublic_qualified_accesses == setdiff(Set(_NONPUBLIC_QUALIFIED_ACCESS_ALLOWLIST),
    VERSION >= v"1.14-" ? _PUBLIC_SINCE_JULIA_1_14 : ())
@test Docs.undocumented_names(DiffMoM) == [:DiffMoM]
# The prompt displays the elements of a matrix. An operator without them needs a display
# of its own, also as a part of a result.
operator_types = filter(
    type -> type isa Union{DataType,UnionAll} && type <: AbstractMatrix &&
        parentmodule(type) === DiffMoM,
    [getglobal(DiffMoM, name) for name in names(DiffMoM; all=true) if isdefined(DiffMoM, name)])
@test length(operator_types) > 20
@test isempty(filter(operator_types) do type
    all(parentmodule(which(signature...)) !== DiffMoM
        for signature in ((show, (IO, type)), (getindex, (type, Int, Int))))
end)
# A docstring belongs to the definition right below it. A helper that is written
# between the two takes the text away from the public function.
misplaced_docstrings = [
    String(signature[1]) => binding.var
    for (binding, documentation) in Docs.meta(DiffMoM)
    for docstring in values(documentation.docs)
    for signature in (match(r"\A\s*(\w+!?)\(", join(docstring.text)),)
    if signature !== nothing && Symbol(signature[1]) !== binding.var &&
       Base.isexported(DiffMoM, Symbol(signature[1]))
]
@test isempty(misplaced_docstrings)
# An integer such as `aca_eta=2` is a number, too. No argument or keyword of a public
# function is declared as `Float64` alone.
narrow_arguments = String[]
for name in names(DiffMoM)
    public_function = getglobal(DiffMoM, name)
    public_function isa Function || continue
    for method in methods(public_function)
        method.module === DiffMoM || continue
        # The declared types of keywords belong to a function of their own.
        body = isempty(Base.kwarg_decl(method)) ? () : methods(Base.bodyfunction(method))
        for definition in (method, body...)
            types = Base.unwrap_unionall(definition.sig).parameters[2:end]
            for (argument, type) in zip(Base.method_argnames(definition)[2:end], types)
                type in (Float64, Union{Nothing,Float64}) &&
                    push!(narrow_arguments, "$name: $argument")
            end
        end
    end
end
@test isempty(narrow_arguments)
