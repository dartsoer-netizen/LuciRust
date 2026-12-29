# Workflow

For the main session only. Agents get their part from their skill and their task.

1. **Task.** Show the open tasks of [status.md](status.md) in plain words and recommend the next one. The user chooses. Ask about what is unclear, one question at a time, with a recommendation.
2. **Plan.** Let `reader` find the facts. Then at most ten lines in the chat: what changes, what does not, how we will see that it is done, which tests are added. **No code before the user's yes.** If the plan turns out wrong, come back here.
3. **Work.** In small steps that build and pass alone. For each: `coder` writes it, the main session reads the diff, `tester` checks it. Then `/code-review` once for the whole change. Fix real errors; leave out what only adds layers or tests for cases that cannot happen. A warning or a test that did not pass goes back to `coder`, never into a commit. FAILED from `tester` stays FAILED until a new run of `tester` says otherwise; the main session does not overrule it.
4. **Result.** Move the finished task to [complete.md](complete.md), commit signed, and report: what is done, what proves it, what is not checked, which tests were added or removed. **Push only after the user's yes.** The next task gets a new session.

## Agents

- The main session writes documents and rules, no code. `coder` writes code, tests and build files, small edits included. `reader` reads files over about 200 lines and does wide searches and measurements.
- An agent does not know the conversation. Its task names the goal, how it is checked, what must not be touched, the base commit and the folder for logs; for `tester` also the number of tests of the last run.
- A report is a claim: check its numbers against the source.
- Few agents at a time, one `coder` in one working tree. When told to wait, stop them and start no new ones.
- An agent that starts right after a change of its file or skill can still get the old version.

## When a task needs more than one session

Write `new/docs/changes/<name>.md`, at most one page: the goal, what is not included, when it is done, the steps with a mark for each finished one, open questions. Start a new session from it. Remove it with the last commit.

After two failed corrections of the same thing, stop, find the cause and start fresh.
