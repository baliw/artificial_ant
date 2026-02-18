# 🐜 GP Artificial Ant — Santa Fe Trail Solver

A **Genetic Programming** engine written in Rust that evolves programs to solve the classic *Artificial Ant* problem on the **Santa Fe Trail**.

![Rust](https://img.shields.io/badge/Rust-1.70%2B-orange)

## The Problem

An ant is placed on a 32×32 toroidal grid containing **89 food pellets** arranged
along the "Santa Fe Trail." The ant can only sense one cell ahead and must eat as
many pellets as possible within **600 time steps**.

### Evolved Program Primitives

| Type      | Node           | Description                              |
|-----------|----------------|------------------------------------------|
| Terminal  | `Move`         | Move one cell forward (costs 1 step)     |
| Terminal  | `TurnLeft`     | Rotate 90° left (costs 1 step)           |
| Terminal  | `TurnRight`    | Rotate 90° right (costs 1 step)          |
| Function  | `IfFoodAhead`  | Branch: if food in front → child A, else → child B |
| Function  | `Prog2`        | Sequence: execute child A then child B   |
| Function  | `Prog3`        | Sequence: execute A, then B, then C      |

## Build & Run

```bash
# Clone / copy the project, then:
cd gp-ant
cargo build --release
cargo run --release
```

Requires **Rust 1.70+** and a terminal with ANSI color support.

## Dashboard

The live terminal display shows:

```
╔══════════════════════════════════════════════════════════════════════════╗
║    🐜  GENETIC PROGRAMMING — ARTIFICIAL ANT (SANTA FE TRAIL)  🐜       ║
╚══════════════════════════════════════════════════════════════════════════╝

  Generation: 42    Best: 81/89    Avg: 53.2    Time: 3.4s
  Tree Size: 37     Depth: 8       Avg Size: 41.7

  Food Eaten:  ████████████████████████████████████░░░░░ 81/89

  Best Fitness History: ▁▂▂▃▃▄▄▅▅▅▅▆▆▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇█████████
   Avg Fitness History: ▁▁▂▂▂▃▃▃▃▃▄▄▄▄▄▅▅▅▅▅▅▅▅▅▅▅▆▆▆▆▆▆▆▆▆▆▆▆▆▆

  Trail (● eaten  ◆ missed  · path):
  ╔════════════════════════════════════════════════════════════════╗
  ║  ● ● ●                                                       ║
  ║      ●                                                        ║
  ...
```

### Legend
- **●** (green) — food pellet successfully eaten
- **◆** (red) — food pellet the ant missed
- **·** (dim) — empty cell the ant walked through
- **▶▼◀▲** (blue bg) — ant's final position and direction
- **Sparklines** — best/average fitness over generations

## Configuration

All parameters are constants at the top of `src/main.rs`:

| Parameter          | Default | Description                           |
|--------------------|---------|---------------------------------------|
| `POP_SIZE`         | 500     | Population size                       |
| `MAX_GENERATIONS`  | 100     | Maximum generations before stopping   |
| `TOURNAMENT_SIZE`  | 7       | Tournament selection pressure         |
| `CROSSOVER_RATE`   | 0.90    | Probability of subtree crossover      |
| `MUTATION_RATE`    | 0.05    | Probability of subtree mutation       |
| `MAX_INIT_DEPTH`   | 6       | Max depth during initialisation       |
| `MAX_TREE_DEPTH`   | 17      | Hard depth limit for offspring        |
| `MAX_TREE_NODES`   | 300     | Hard node count limit (bloat control) |
| `PARSIMONY_COEFF`  | 0.15    | Penalty per node in adjusted fitness  |

## Algorithm Details

- **Initialisation**: Ramped half-and-half (depths 2–6)
- **Selection**: Tournament (size 7)
- **Crossover**: Subtree crossover with 90% function-node bias
- **Mutation**: Subtree replacement (random tree depth 1–4)
- **Elitism**: Top 1 individual preserved each generation
- **Bloat control**: Parsimony pressure + hard depth/size limits
- **Fitness**: Raw = pellets eaten; Adjusted = raw − 0.15 × tree_size

## Typical Results

The algorithm typically finds a **perfect 89/89 solution** within 20–60
generations, depending on the random seed. Most runs solve it; occasionally
a run may stall around 80–85 and benefit from a restart or increased
population size.

## License

MIT — do whatever you want with it.
