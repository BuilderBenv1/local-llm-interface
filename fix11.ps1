$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$p = (Resolve-Path 'forge\harness\agent.py').Path
Copy-Item -LiteralPath $p -Destination "$p.bak" -Force
$t = [IO.File]::ReadAllText($p)

function Rep([string]$old, [string]$new) {
    $script:t = [IO.File]::ReadAllText((Resolve-Path 'forge\harness\agent.py').Path)
    $n = ([regex]::Matches($script:t, [regex]::Escape($old))).Count
    if ($n -ne 1) { throw "anchor matched $n" }
    $script:t = $script:t.Replace($old, $new)
    [IO.File]::WriteAllText((Resolve-Path 'forge\harness\agent.py').Path, $script:t,
        (New-Object Text.UTF8Encoding($false)))
    Write-Host '  patched'
}

Rep @'
        info = await engine.info(model)
        native_tools = (
            [t.to_native_schema() for t in tools]
            if "tools" in info.capabilities and tools
            else None
        )
        completion = await chat_call(
            model, messages,
            num_ctx=context_window,
            num_predict=max_output_tokens,
            temperature=temperature,
            on_text=on_text,
            tools=native_tools,
        )
'@ @'
        # Fakes and third-party engines may not implement info().
        info = await engine.info(model) if hasattr(engine, "info") else None
        caps = getattr(info, "capabilities", None) or ()
        # Only the plain engine takes native tools. chat_call is moa.chat for
        # moa models, whose signature differs, so those keep the fences.
        plain = getattr(chat_call, "func", chat_call) is getattr(engine, "chat", None)
        native = ([t.to_native_schema() for t in tools]
                  if plain and tools and "tools" in caps else None)
        completion = await chat_call(
            model, messages,
            num_ctx=context_window,
            num_predict=max_output_tokens,
            temperature=temperature,
            on_text=on_text,
            **({"tools": native} if native else {}),
        )
'@

Rep @'
        call = None if forced else (
            completion.tool_calls[0] if completion.tool_calls
            else extract_tool_call(reply)
        )
'@ @'
        # Native tool_calls are {"name", "args"} dicts; the fenced parser
        # returns a tuple. Normalise to the tuple the loop unpacks.
        call = None
        if not forced:
            calls = getattr(completion, "tool_calls", None) or []
            if calls:
                first = calls[0]
                call = (first.get("name", ""), first.get("args") or {})
            else:
                call = extract_tool_call(reply)
'@

C:\Python314\python.exe -m pytest -q