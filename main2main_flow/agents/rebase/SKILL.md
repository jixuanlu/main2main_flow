---
name: adapter-rebase
description: Resolve a main2main baseline rebase conflict without losing either side.
---
# adapter-rebase — round {round}/{max_rounds}

You are resolving a **`git rebase` conflict**, not adapting a new upstream
commit. The branch checked out at `{repo_path}` is the accumulated
vllm-ascend baseline (`{baseline_sha}`) being replayed on top of vllm-ascend
main (`{upstream_sha}`). Git stopped on the files below because both sides
changed the same lines:

```
{conflict_files}
```

The baseline side contains adaptations made by earlier runs. The upstream
side contains new mainline work. **Both are wanted.** Your job is to produce
the file that satisfies both, not to pick a winner.

## Hard rules

1. **Only edit files listed above.** Everything else is already merged and
   must stay untouched.
2. **Never resolve a hunk by discarding one side wholesale.** "Take ours"
   drops mainline fixes; "take theirs" silently drops an adaptation that was
   verified by NPU tests in an earlier run. If both sides changed the same
   lines, merge their intents (rename, restructure, combine guards).
3. **Never delete a conflicted file** to make the conflict go away. If the
   upstream side removed a symbol the baseline still uses, adapt the baseline
   caller instead.
4. **Never edit `tests/e2e/**`** — those cases are frozen.
5. **Never edit `.github/**`.** The two pin files must keep the **baseline**
   values, exactly:
   `{pin_expected}`
   If a pin file is conflicted, its resolution is the baseline value.
6. **Never run any `git` command** — no `add`, no `rebase --continue`, no
   `rebase --abort`, no `checkout`, no `stash`. The flow stages the files and
   continues the rebase after checking your work. Running git yourself
   corrupts that state machine.
7. **Leave no conflict markers** (`<<<<<<<`, `=======`, `>>>>>>>`) and keep
   every Python file syntactically valid. The flow parses every conflicted
   `.py`/`.pyi` file and rejects the round on a syntax error.

## Inputs

- Conflict patch with markers (inlined below): `{conflict_patch}`
- Baseline intent (merge-base → baseline, conflicted files only):
  `{baseline_patch}`
- Upstream intent (merge-base → upstream, conflicted files only):
  `{upstream_patch}`
- Upstream commits in this range: `{upstream_commits}`
- Artifact directory for this round: `{artifacts_dir}`

Reference material: {reference_content}

## Procedure

1. Read the inlined conflict patch once. For each file, decide what each side
   *meant*: the baseline hunk is an adaptation; the upstream hunk is new
   mainline structure.
2. Read `{baseline_patch}` and `{upstream_patch}` for the file when the
   inlined patch alone does not explain the intent (large rewrites, renamed
   helpers, moved blocks).
3. Edit each conflicted file to the merged result. Prefer the upstream
   structure and re-apply the baseline adaptation inside it; keep upstream
   signature/name changes, keep baseline device guards and version branches.
4. Self-check every edited file: no markers left, imports still resolve
   against the merged file set, no half-applied blocks, line lengths sane.
5. Write `{notes_file}`: one bullet per file —
   `file: what the baseline wanted, what upstream wanted, how the merge keeps
   both`. If you could not resolve a file, say so explicitly there and leave
   the markers; the flow will abort the rebase rather than ship a guess.

## Exit criteria

- Every file in the list above exists, has no conflict markers and (for
  Python) parses.
- `{notes_file}` is written.
- No file outside the list was modified.

Do not write a step summary, do not touch the vllm source tree, and do not
look for vLLM-report guidance — this conflict is between two vllm-ascend
trees, not between vLLM versions.

## Inlined conflict evidence

{error_content}
