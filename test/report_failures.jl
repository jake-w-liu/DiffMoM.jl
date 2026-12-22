# GitHub shows the log of a run only to signed-in users, but the annotations of a
# run to everyone. `report_failures` writes one annotation for each failed test
# and then passes the error on.
using Test: TestSetException

function _failed_results(err)
    while err isa LoadError
        err = err.error
    end
    return err isa TestSetException ? err.errors_and_fails : Any[err]
end

function _annotation(result)
    text = result isa Exception ? sprint(showerror, result) : sprint(show, result)
    source = hasproperty(result, :source) ? result.source : nothing
    place = source isa LineNumberNode ?
        " file=test/$(basename(string(source.file))),line=$(source.line)" : ""
    text = replace(first(text, 1500), "%" => "%25", "\r" => "%0D", "\n" => "%0A")
    return "::error$place::$text"
end

function report_failures(body)
    try
        return body()
    catch err
        if get(ENV, "GITHUB_ACTIONS", "false") == "true"
            # GitHub keeps ten annotations of one step.
            foreach(println ∘ _annotation, Iterators.take(_failed_results(err), 10))
        end
        rethrow()
    end
end
