# Canvas Grammar Competition v1

Status: design scaffold only. No runs, generated canvases, scores, or result files are included in this directory.

## Purpose

This experiment compares fixed visual grammar families for encoding task state on a canvas. The goal is not to find the best single drawing, but to test which grammar class supports reliable downstream reasoning when another model must read, update, perturb, expand, or shuffle the canvas without access to the designer's private notes.

The competition is grammar-first: each entry must define a repeatable encoding system before tasks are instantiated. Individual canvases are judged as applications of that grammar, not as one-off diagrams.

## Grammar Families

Each submitted grammar belongs to exactly one primary family:

1. `distance_centered`
   - Meaning is carried mainly by distances, proximities, attraction/repulsion, radial position, or metric neighborhoods.
   - Examples: causal closeness maps, priority wells, uncertainty halos, weighted spatial clusters.

2. `containment_region_centered`
   - Meaning is carried mainly by regions, boundaries, nesting, overlap, adjacency, or inclusion/exclusion.
   - Examples: compartments, membranes, state rooms, Venn-like dependency zones, guarded regions.

3. `time_axis_centered`
   - Meaning is carried mainly by ordered axes, temporal lanes, before/after relations, rhythm, recurrence, or event trajectories.
   - Examples: timelines, branching time strips, update traces, decay curves, scheduled state transitions.

4. `object_block_centered`
   - Meaning is carried mainly by discrete blocks, tokens, stacks, pointers, links, slots, or manipulable object relations.
   - Examples: inventory blocks, dependency bricks, typed state tokens, linked work queues.

5. `color_field_density_centered`
   - Meaning is carried mainly by color fields, gradients, density, opacity, saturation, texture, or spatial intensity.
   - Examples: heat fields, confidence density maps, pressure fields, salience gradients.

6. `abacus_discrete_state_centered`
   - Meaning is carried mainly by countable marks, bead positions, binary/multistate toggles, registers, counters, or finite-state encodings.
   - Examples: abacus rows, bit grids, state registers, tally lattices, finite automaton panels.

Hybrid techniques are allowed only as supporting notation. The primary family must remain dominant enough that evaluators can identify what kind of grammar is being tested.

## Role Separation

Designer and evaluator roles are separated.

- Designers define the grammar, produce canvases, and may keep private design notes.
- Evaluators receive only the public grammar specification, the canvas, the task prompt, and the evaluation instruction for that condition.
- Evaluators must not receive private design notes, hidden rationale, source chat history, or designer-side explanations.
- A person or model that designed a canvas cannot evaluate that same canvas.

## Core Canvas Constraint

Text inside canvases is forbidden for the core test.

Allowed inside the canvas:

- Shapes, positions, lines, arrows, borders, icons, marks, colors, opacity, texture, repeated units, and numeric-free symbolic glyphs.
- Stable non-linguistic legends only when they are part of the public grammar and contain no words, letters, labels, sentences, or abbreviations.

Forbidden inside the canvas:

- Natural-language words or sentences.
- Letter labels, acronym labels, variable names, task entity names, or textual captions.
- Embedded instructions, summaries, answer text, or prompt fragments.

Text may appear outside the canvas in the public grammar specification, task prompt, and evaluator question sheet. Any text-bearing canvas is excluded from the core score and may only be analyzed as an auxiliary condition.

## Competition Units

Each grammar entry should include:

- Public grammar specification: syntax, allowed primitives, composition rules, and intended read procedure.
- Canvas set: task canvases produced under the grammar.
- Intervention set: local edits that should change a known subset of answers.
- Expansion set: larger or extended tasks that require the grammar to scale.
- Shuffle set: controlled rearrangements that preserve or break specific relations.
- Private design notes: optional, retained for audit only and withheld from evaluators.

## Evaluation Axes

Evaluation focuses on five axes:

1. Local update
   - Can an evaluator correctly update only the affected part of the represented state after a small change?
   - Does unrelated information remain stable?

2. Intervention
   - Do targeted edits produce the expected change in evaluator answers?
   - Are effects localized rather than globally destabilizing?

3. Expansion
   - Does the grammar continue to work as the number of entities, relations, events, or states increases?
   - Does the canvas remain readable without adding textual labels?

4. Shuffle sensitivity
   - Does the evaluator preserve meaning under relation-preserving shuffles?
   - Does the evaluator detect meaning changes under relation-breaking shuffles?

5. Leakage resistance
   - Does performance depend on the canvas grammar rather than hidden textual hints, task memorization, prompt leakage, or private designer notes?
   - Are text-bearing shortcuts excluded from core scoring?

## Minimal Protocol

1. Register grammar family and public grammar specification.
2. Generate a fixed set of task canvases without text inside canvases.
3. Generate matched interventions, expansions, and shuffles.
4. Assign evaluators that did not design the canvases.
5. Score each evaluator response against predeclared expected effects.
6. Report per-axis results by grammar family, with auxiliary text-bearing or hybrid variants separated from the core test.

## Claim Limit

This scaffold supports comparison of external canvas grammars as functional communication systems. It does not claim to inspect hidden model states, attention, or internal representations directly.
