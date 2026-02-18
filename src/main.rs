// =============================================================================
// Genetic Programming — Artificial Ant on the Santa Fe Trail
// =============================================================================
//
// Classic GP benchmark: evolve a program that guides an ant along a 32×32
// toroidal grid to eat as many of the 89 food pellets as possible within
// 600 time steps.
//
// Terminal set : Move, TurnLeft, TurnRight
// Function set : IfFoodAhead(then, else), Prog2(a, b), Prog3(a, b, c)
//
// Uses tournament selection, subtree crossover/mutation, ramped half‑and‑half
// initialisation, and elitism.  ANSI escape sequences render a live dashboard.
// =============================================================================

use rand::prelude::*;
use std::fmt;
use std::io::{self, Write};
use std::time::Instant;

// ─── Constants (fixed by the trail data) ────────────────────────────────────

const GRID_W: usize = 32;
const GRID_H: usize = 32;
const FOOD_COUNT: usize = 89;

// ─── Config ──────────────────────────────────────────────────────────────────

struct Config {
    max_steps: usize,
    pop_size: usize,
    max_generations: usize,
    tournament_size: usize,
    crossover_rate: f64,
    mutation_rate: f64,
    elitism: usize,
    max_init_depth: usize,
    max_tree_depth: usize,
    max_tree_nodes: usize,
    parsimony_coeff: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            max_steps: 600,
            pop_size: 500,
            max_generations: 100,
            tournament_size: 7,
            crossover_rate: 0.90,
            mutation_rate: 0.05,
            elitism: 1,
            max_init_depth: 6,
            max_tree_depth: 17,
            max_tree_nodes: 300,
            parsimony_coeff: 0.15,
        }
    }
}

fn parse_usize_arg(key: &str, val: &str) -> usize {
    val.parse().unwrap_or_else(|_| {
        eprintln!("Invalid value for {}: '{}' (expected integer)", key, val);
        std::process::exit(1);
    })
}

fn parse_f64_arg(key: &str, val: &str) -> f64 {
    val.parse().unwrap_or_else(|_| {
        eprintln!("Invalid value for {}: '{}' (expected float)", key, val);
        std::process::exit(1);
    })
}

fn print_help() {
    println!("Usage: gp-ant [OPTIONS]");
    println!();
    println!("Options:");
    println!("  --pop-size <N>          Population size (default: 500)");
    println!("  --max-gen <N>           Max generations (default: 100)");
    println!("  --tournament <N>        Tournament size (default: 7)");
    println!("  --crossover <F>         Crossover rate 0.0-1.0 (default: 0.90)");
    println!("  --mutation <F>          Mutation rate 0.0-1.0 (default: 0.05)");
    println!("  --elitism <N>           Elitism count (default: 1)");
    println!("  --max-steps <N>         Max ant steps per evaluation (default: 600)");
    println!("  --max-init-depth <N>    Max initial tree depth (default: 6)");
    println!("  --max-depth <N>         Max tree depth (default: 17)");
    println!("  --max-nodes <N>         Max tree nodes (default: 300)");
    println!("  --parsimony <F>         Parsimony coefficient (default: 0.15)");
    println!("  -h, --help              Show this help message");
}

fn parse_args() -> Config {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            key => {
                if i + 1 >= args.len() {
                    eprintln!("Expected value after '{}'", key);
                    eprintln!("Run with --help for usage.");
                    std::process::exit(1);
                }
                let val = &args[i + 1];
                match key {
                    "--pop-size"       => cfg.pop_size = parse_usize_arg(key, val),
                    "--max-gen"        => cfg.max_generations = parse_usize_arg(key, val),
                    "--tournament"     => cfg.tournament_size = parse_usize_arg(key, val),
                    "--crossover"      => cfg.crossover_rate = parse_f64_arg(key, val),
                    "--mutation"       => cfg.mutation_rate = parse_f64_arg(key, val),
                    "--elitism"        => cfg.elitism = parse_usize_arg(key, val),
                    "--max-steps"      => cfg.max_steps = parse_usize_arg(key, val),
                    "--max-init-depth" => cfg.max_init_depth = parse_usize_arg(key, val),
                    "--max-depth"      => cfg.max_tree_depth = parse_usize_arg(key, val),
                    "--max-nodes"      => cfg.max_tree_nodes = parse_usize_arg(key, val),
                    "--parsimony"      => cfg.parsimony_coeff = parse_f64_arg(key, val),
                    _ => {
                        eprintln!("Unknown option: {}", key);
                        eprintln!("Run with --help for usage.");
                        std::process::exit(1);
                    }
                }
                i += 2;
            }
        }
    }
    cfg
}

// ─── Santa Fe Trail ──────────────────────────────────────────────────────────
// 32×32 grid.  1 = food, 0 = empty.  89 pellets total.

#[rustfmt::skip]
const SANTA_FE_TRAIL: [[u8; GRID_W]; GRID_H] = [
    [0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,0],
    [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0],
    [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0],
    [0,0,0,1,1,1,1,0,1,1,1,1,1,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,1,1,1,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0],
    [0,0,0,1,1,0,0,1,1,1,1,1,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,0,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
];

// ─── Direction ───────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum Dir {
    East,
    South,
    West,
    North,
}

impl Dir {
    fn left(self) -> Dir {
        match self {
            Dir::East => Dir::North,
            Dir::North => Dir::West,
            Dir::West => Dir::South,
            Dir::South => Dir::East,
        }
    }
    fn right(self) -> Dir {
        match self {
            Dir::East => Dir::South,
            Dir::South => Dir::West,
            Dir::West => Dir::North,
            Dir::North => Dir::East,
        }
    }
    fn delta(self) -> (i32, i32) {
        match self {
            Dir::East => (1, 0),
            Dir::South => (0, 1),
            Dir::West => (-1, 0),
            Dir::North => (0, -1),
        }
    }
    fn arrow(self) -> char {
        match self {
            Dir::East => '▶',
            Dir::South => '▼',
            Dir::West => '◀',
            Dir::North => '▲',
        }
    }
}

// ─── GP Tree ─────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
enum Node {
    // Terminals
    Move,
    TurnLeft,
    TurnRight,
    // Functions
    IfFoodAhead(Box<Node>, Box<Node>),
    Prog2(Box<Node>, Box<Node>),
    Prog3(Box<Node>, Box<Node>, Box<Node>),
}

impl Node {
    fn depth(&self) -> usize {
        match self {
            Node::Move | Node::TurnLeft | Node::TurnRight => 1,
            Node::IfFoodAhead(a, b) | Node::Prog2(a, b) => 1 + a.depth().max(b.depth()),
            Node::Prog3(a, b, c) => 1 + a.depth().max(b.depth()).max(c.depth()),
        }
    }

    fn size(&self) -> usize {
        match self {
            Node::Move | Node::TurnLeft | Node::TurnRight => 1,
            Node::IfFoodAhead(a, b) | Node::Prog2(a, b) => 1 + a.size() + b.size(),
            Node::Prog3(a, b, c) => 1 + a.size() + b.size() + c.size(),
        }
    }

    fn is_terminal(&self) -> bool {
        matches!(self, Node::Move | Node::TurnLeft | Node::TurnRight)
    }

    /// Collect references to all subtree positions (indexed by pre-order traversal).
    fn count_nodes(&self) -> usize {
        self.size()
    }

    /// Get a reference to the subtree at pre-order index `idx`.
    fn get_subtree(&self, idx: usize) -> Option<&Node> {
        let mut counter = 0;
        self.get_subtree_inner(idx, &mut counter)
    }

    fn get_subtree_inner(&self, idx: usize, counter: &mut usize) -> Option<&Node> {
        if *counter == idx {
            return Some(self);
        }
        *counter += 1;
        match self {
            Node::Move | Node::TurnLeft | Node::TurnRight => None,
            Node::IfFoodAhead(a, b) | Node::Prog2(a, b) => {
                a.get_subtree_inner(idx, counter)
                    .or_else(|| b.get_subtree_inner(idx, counter))
            }
            Node::Prog3(a, b, c) => a
                .get_subtree_inner(idx, counter)
                .or_else(|| b.get_subtree_inner(idx, counter))
                .or_else(|| c.get_subtree_inner(idx, counter)),
        }
    }

    /// Replace the subtree at pre-order index `idx` with `replacement`.
    fn replace_subtree(&self, idx: usize, replacement: &Node) -> Node {
        let mut counter = 0;
        self.replace_inner(idx, replacement, &mut counter)
    }

    fn replace_inner(&self, idx: usize, replacement: &Node, counter: &mut usize) -> Node {
        if *counter == idx {
            return replacement.clone();
        }
        *counter += 1;
        match self {
            Node::Move => Node::Move,
            Node::TurnLeft => Node::TurnLeft,
            Node::TurnRight => Node::TurnRight,
            Node::IfFoodAhead(a, b) => Node::IfFoodAhead(
                Box::new(a.replace_inner(idx, replacement, counter)),
                Box::new(b.replace_inner(idx, replacement, counter)),
            ),
            Node::Prog2(a, b) => Node::Prog2(
                Box::new(a.replace_inner(idx, replacement, counter)),
                Box::new(b.replace_inner(idx, replacement, counter)),
            ),
            Node::Prog3(a, b, c) => Node::Prog3(
                Box::new(a.replace_inner(idx, replacement, counter)),
                Box::new(b.replace_inner(idx, replacement, counter)),
                Box::new(c.replace_inner(idx, replacement, counter)),
            ),
        }
    }
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Node::Move => write!(f, "Move"),
            Node::TurnLeft => write!(f, "Left"),
            Node::TurnRight => write!(f, "Right"),
            Node::IfFoodAhead(a, b) => write!(f, "IfFood({}, {})", a, b),
            Node::Prog2(a, b) => write!(f, "Seq2({}, {})", a, b),
            Node::Prog3(a, b, c) => write!(f, "Seq3({}, {}, {})", a, b, c),
        }
    }
}

// Pretty print tree with indentation
fn pretty_tree(node: &Node, indent: usize, prefix: &str, buf: &mut String) {
    let pad: String = " ".repeat(indent);
    match node {
        Node::Move => buf.push_str(&format!("{}{}\x1b[33mMove\x1b[0m\n", pad, prefix)),
        Node::TurnLeft => buf.push_str(&format!("{}{}\x1b[33mLeft\x1b[0m\n", pad, prefix)),
        Node::TurnRight => buf.push_str(&format!("{}{}\x1b[33mRight\x1b[0m\n", pad, prefix)),
        Node::IfFoodAhead(a, b) => {
            buf.push_str(&format!("{}{}\x1b[36mIfFoodAhead\x1b[0m\n", pad, prefix));
            pretty_tree(a, indent + 2, "├─T: ", buf);
            pretty_tree(b, indent + 2, "└─F: ", buf);
        }
        Node::Prog2(a, b) => {
            buf.push_str(&format!("{}{}\x1b[35mProg2\x1b[0m\n", pad, prefix));
            pretty_tree(a, indent + 2, "├─ ", buf);
            pretty_tree(b, indent + 2, "└─ ", buf);
        }
        Node::Prog3(a, b, c) => {
            buf.push_str(&format!("{}{}\x1b[35mProg3\x1b[0m\n", pad, prefix));
            pretty_tree(a, indent + 2, "├─ ", buf);
            pretty_tree(b, indent + 2, "├─ ", buf);
            pretty_tree(c, indent + 2, "└─ ", buf);
        }
    }
}

// ─── Random Tree Generation ─────────────────────────────────────────────────

fn random_terminal(rng: &mut impl Rng) -> Node {
    match rng.gen_range(0..3) {
        0 => Node::Move,
        1 => Node::TurnLeft,
        _ => Node::TurnRight,
    }
}

fn random_function(rng: &mut impl Rng, children: Vec<Node>) -> Node {
    match rng.gen_range(0..3) {
        0 => Node::IfFoodAhead(
            Box::new(children[0].clone()),
            Box::new(children[1].clone()),
        ),
        1 => Node::Prog2(
            Box::new(children[0].clone()),
            Box::new(children[1].clone()),
        ),
        _ => Node::Prog3(
            Box::new(children[0].clone()),
            Box::new(children[1].clone()),
            Box::new(if children.len() > 2 {
                children[2].clone()
            } else {
                random_terminal(rng)
            }),
        ),
    }
}

/// Generate a random tree: `full` = all branches reach max depth.
fn gen_tree(rng: &mut impl Rng, depth: usize, full: bool) -> Node {
    if depth <= 1 {
        return random_terminal(rng);
    }
    // If not full, randomly pick terminal or function
    if !full && rng.gen_bool(0.3) {
        return random_terminal(rng);
    }
    let c1 = gen_tree(rng, depth - 1, full);
    let c2 = gen_tree(rng, depth - 1, full);
    let c3 = gen_tree(rng, depth - 1, full);
    random_function(rng, vec![c1, c2, c3])
}

/// Ramped half-and-half initialisation.
fn init_population(rng: &mut impl Rng, cfg: &Config) -> Vec<Node> {
    let mut pop = Vec::with_capacity(cfg.pop_size);
    let depths: Vec<usize> = (2..=cfg.max_init_depth).collect();
    for i in 0..cfg.pop_size {
        let d = depths[i % depths.len()];
        let full = i % 2 == 0;
        pop.push(gen_tree(rng, d, full));
    }
    pop
}

// ─── Ant Simulation ──────────────────────────────────────────────────────────

#[derive(Clone)]
struct AntState {
    x: usize,
    y: usize,
    dir: Dir,
    eaten: usize,
    steps: usize,
    max_steps: usize,
    grid: [[u8; GRID_W]; GRID_H],
    visited: [[bool; GRID_W]; GRID_H],
}

impl AntState {
    fn new(max_steps: usize) -> Self {
        AntState {
            x: 0,
            y: 0,
            dir: Dir::East,
            eaten: 0,
            steps: 0,
            max_steps,
            grid: SANTA_FE_TRAIL,
            visited: [[false; GRID_W]; GRID_H],
        }
    }

    fn ahead_pos(&self) -> (usize, usize) {
        let (dx, dy) = self.dir.delta();
        let nx = ((self.x as i32 + dx).rem_euclid(GRID_W as i32)) as usize;
        let ny = ((self.y as i32 + dy).rem_euclid(GRID_H as i32)) as usize;
        (nx, ny)
    }

    fn food_ahead(&self) -> bool {
        let (nx, ny) = self.ahead_pos();
        self.grid[ny][nx] == 1
    }

    fn do_move(&mut self) {
        if self.steps >= self.max_steps {
            return;
        }
        let (nx, ny) = self.ahead_pos();
        self.x = nx;
        self.y = ny;
        self.visited[ny][nx] = true;
        if self.grid[ny][nx] == 1 {
            self.eaten += 1;
            self.grid[ny][nx] = 0;
        }
        self.steps += 1;
    }

    fn do_left(&mut self) {
        if self.steps >= self.max_steps {
            return;
        }
        self.dir = self.dir.left();
        self.steps += 1;
    }

    fn do_right(&mut self) {
        if self.steps >= self.max_steps {
            return;
        }
        self.dir = self.dir.right();
        self.steps += 1;
    }
}

/// Execute a GP tree on an ant.
fn execute(node: &Node, ant: &mut AntState) {
    if ant.steps >= ant.max_steps {
        return;
    }
    match node {
        Node::Move => ant.do_move(),
        Node::TurnLeft => ant.do_left(),
        Node::TurnRight => ant.do_right(),
        Node::IfFoodAhead(then_branch, else_branch) => {
            if ant.food_ahead() {
                execute(then_branch, ant);
            } else {
                execute(else_branch, ant);
            }
        }
        Node::Prog2(a, b) => {
            execute(a, ant);
            execute(b, ant);
        }
        Node::Prog3(a, b, c) => {
            execute(a, ant);
            execute(b, ant);
            execute(c, ant);
        }
    }
}

/// Run the program repeatedly until the ant exhausts its steps.
fn evaluate(tree: &Node, cfg: &Config) -> (usize, AntState) {
    let mut ant = AntState::new(cfg.max_steps);
    ant.visited[0][0] = true;
    // Consume food at starting position if present
    if ant.grid[0][0] == 1 {
        ant.eaten += 1;
        ant.grid[0][0] = 0;
    }
    while ant.steps < cfg.max_steps {
        execute(tree, &mut ant);
    }
    let eaten = ant.eaten;
    (eaten, ant)
}

/// Fitness: raw = food eaten.  Adjusted fitness adds parsimony pressure.
fn fitness(tree: &Node, cfg: &Config) -> f64 {
    let (eaten, _) = evaluate(tree, cfg);
    eaten as f64 - cfg.parsimony_coeff * tree.size() as f64
}

fn raw_fitness(tree: &Node, cfg: &Config) -> usize {
    evaluate(tree, cfg).0
}

// ─── Genetic Operators ───────────────────────────────────────────────────────

fn tournament_select<'a>(pop: &'a [Node], fits: &[f64], rng: &mut impl Rng, cfg: &Config) -> &'a Node {
    let mut best_idx = rng.gen_range(0..pop.len());
    for _ in 1..cfg.tournament_size {
        let idx = rng.gen_range(0..pop.len());
        if fits[idx] > fits[best_idx] {
            best_idx = idx;
        }
    }
    &pop[best_idx]
}

fn pick_crossover_point(tree: &Node, size: usize, rng: &mut impl Rng) -> usize {
    for _ in 0..20 {
        let idx = rng.gen_range(0..size);
        let node = tree.get_subtree(idx).unwrap();
        if !node.is_terminal() || rng.gen_bool(0.1) {
            return idx;
        }
    }
    rng.gen_range(0..size)
}

fn crossover(p1: &Node, p2: &Node, rng: &mut impl Rng, cfg: &Config) -> (Node, Node) {
    let s1 = p1.count_nodes();
    let s2 = p2.count_nodes();
    if s1 < 2 || s2 < 2 {
        return (p1.clone(), p2.clone());
    }

    let pt1 = pick_crossover_point(p1, s1, rng);
    let pt2 = pick_crossover_point(p2, s2, rng);

    let sub1 = p1.get_subtree(pt1).unwrap().clone();
    let sub2 = p2.get_subtree(pt2).unwrap().clone();

    let child1 = p1.replace_subtree(pt1, &sub2);
    let child2 = p2.replace_subtree(pt2, &sub1);

    // Enforce depth limit
    let c1 = if child1.depth() <= cfg.max_tree_depth && child1.size() <= cfg.max_tree_nodes {
        child1
    } else {
        p1.clone()
    };
    let c2 = if child2.depth() <= cfg.max_tree_depth && child2.size() <= cfg.max_tree_nodes {
        child2
    } else {
        p2.clone()
    };
    (c1, c2)
}

fn mutate(tree: &Node, rng: &mut impl Rng, cfg: &Config) -> Node {
    let size = tree.count_nodes();
    if size == 0 {
        return tree.clone();
    }
    let pt = rng.gen_range(0..size);
    let depth = rng.gen_range(1..=4);
    let full = rng.gen_bool(0.5);
    let new_subtree = gen_tree(rng, depth, full);
    let result = tree.replace_subtree(pt, &new_subtree);
    if result.depth() <= cfg.max_tree_depth && result.size() <= cfg.max_tree_nodes {
        result
    } else {
        tree.clone()
    }
}

// ─── ANSI Display ────────────────────────────────────────────────────────────

const ESC_CLEAR: &str = "\x1b[2J";
const ESC_HOME: &str = "\x1b[H";
const ESC_BOLD: &str = "\x1b[1m";
const ESC_DIM: &str = "\x1b[2m";
const ESC_RESET: &str = "\x1b[0m";
const ESC_GREEN: &str = "\x1b[32m";
const ESC_YELLOW: &str = "\x1b[33m";
const ESC_CYAN: &str = "\x1b[36m";
const ESC_RED: &str = "\x1b[31m";
const ESC_MAGENTA: &str = "\x1b[35m";
const ESC_WHITE: &str = "\x1b[37m";
const ESC_BG_GREEN: &str = "\x1b[42m";
const ESC_BG_RED: &str = "\x1b[41m";
const ESC_BG_BLUE: &str = "\x1b[44m";
const ESC_BG_YELLOW: &str = "\x1b[43m";

fn render_grid(ant_state: &AntState) -> String {
    let mut out = String::new();
    // Top border
    out.push_str(&format!(
        "  {}╔{}╗{}\n",
        ESC_DIM,
        "══".repeat(GRID_W),
        ESC_RESET
    ));

    for y in 0..GRID_H {
        out.push_str(&format!("  {}║{}", ESC_DIM, ESC_RESET));
        for x in 0..GRID_W {
            if x == ant_state.x && y == ant_state.y {
                // Ant position
                out.push_str(&format!(
                    "{}{}{}{}",
                    ESC_BG_BLUE,
                    ESC_BOLD,
                    ant_state.dir.arrow(),
                    ESC_RESET
                ));
                out.push(' ');
            } else if SANTA_FE_TRAIL[y][x] == 1 && ant_state.grid[y][x] == 0 {
                // Food was here and was eaten
                out.push_str(&format!("{}{}{}", ESC_GREEN, "● ", ESC_RESET));
            } else if SANTA_FE_TRAIL[y][x] == 1 {
                // Food still present (not eaten)
                out.push_str(&format!("{}{}{}", ESC_RED, "◆ ", ESC_RESET));
            } else if ant_state.visited[y][x] {
                // Visited empty cell
                out.push_str(&format!("{}{}{}", ESC_DIM, "· ", ESC_RESET));
            } else {
                out.push_str("  ");
            }
        }
        out.push_str(&format!("{}║{}\n", ESC_DIM, ESC_RESET));
    }
    // Bottom border
    out.push_str(&format!(
        "  {}╚{}╝{}\n",
        ESC_DIM,
        "══".repeat(GRID_W),
        ESC_RESET
    ));
    out
}

fn progress_bar(value: usize, max: usize, width: usize) -> String {
    let ratio = value as f64 / max as f64;
    let filled = (ratio * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);

    let color = if ratio >= 1.0 {
        ESC_GREEN
    } else if ratio >= 0.7 {
        ESC_YELLOW
    } else {
        ESC_RED
    };

    format!(
        "{}{}{}{}{}",
        color,
        "█".repeat(filled),
        ESC_DIM,
        "░".repeat(empty),
        ESC_RESET
    )
}

fn fitness_spark(history: &[usize]) -> String {
    if history.is_empty() {
        return String::new();
    }
    let sparks = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let max = *history.iter().max().unwrap_or(&1) as f64;
    let min = *history.iter().min().unwrap_or(&0) as f64;
    let range = if (max - min).abs() < 0.001 {
        1.0
    } else {
        max - min
    };

    // Show last 40 entries
    let start = if history.len() > 40 {
        history.len() - 40
    } else {
        0
    };
    history[start..]
        .iter()
        .map(|&v| {
            let idx = (((v as f64 - min) / range) * 7.0).round() as usize;
            sparks[idx.min(7)]
        })
        .collect()
}

fn render_dashboard(
    gen: usize,
    best_raw: usize,
    avg_raw: f64,
    best_size: usize,
    best_depth: usize,
    avg_size: f64,
    elapsed: f64,
    history: &[usize],
    avg_history: &[f64],
    ant_state: &AntState,
    best_tree: &Node,
    cfg: &Config,
) {
    let mut out = String::new();
    out.push_str(ESC_HOME);

    // Header
    out.push_str(&format!(
        "  {}{}╔══════════════════════════════════════════════════════════════════════════╗{}\n",
        ESC_BOLD, ESC_CYAN, ESC_RESET
    ));
    out.push_str(&format!(
        "  {}{}║    🐜  GENETIC PROGRAMMING — ARTIFICIAL ANT (SANTA FE TRAIL)  🐜       ║{}\n",
        ESC_BOLD, ESC_CYAN, ESC_RESET
    ));
    out.push_str(&format!(
        "  {}{}╚══════════════════════════════════════════════════════════════════════════╝{}\n\n",
        ESC_BOLD, ESC_CYAN, ESC_RESET
    ));

    // Stats panel
    let solved = if best_raw >= FOOD_COUNT {
        format!("{}  ★ SOLVED ★{}", ESC_GREEN, ESC_RESET)
    } else {
        String::new()
    };

    out.push_str(&format!(
        "  {}Generation:{} {:<5}  {}Best:{} {}/{} {}  {}Avg:{} {:.1}  {}Time:{} {:.1}s{}\n",
        ESC_BOLD,
        ESC_RESET,
        gen,
        ESC_BOLD,
        ESC_RESET,
        best_raw,
        FOOD_COUNT,
        solved,
        ESC_BOLD,
        ESC_RESET,
        avg_raw,
        ESC_BOLD,
        ESC_RESET,
        elapsed,
        ESC_RESET,
    ));

    out.push_str(&format!(
        "  {}Tree Size:{} {:<5}  {}Depth:{} {:<4}  {}Avg Size:{} {:.1}\n",
        ESC_BOLD, ESC_RESET, best_size, ESC_BOLD, ESC_RESET, best_depth, ESC_BOLD, ESC_RESET, avg_size,
    ));

    out.push_str(&format!(
        "\n  {}Food Eaten:{}  {} {}/{}\n",
        ESC_BOLD,
        ESC_RESET,
        progress_bar(best_raw, FOOD_COUNT, 40),
        best_raw,
        FOOD_COUNT,
    ));

    // Sparkline
    out.push_str(&format!(
        "\n  {}Best Fitness History:{} {}{}{}\n",
        ESC_BOLD,
        ESC_RESET,
        ESC_GREEN,
        fitness_spark(history),
        ESC_RESET,
    ));

    // Average history sparkline
    let avg_int: Vec<usize> = avg_history.iter().map(|x| *x as usize).collect();
    out.push_str(&format!(
        "  {} Avg Fitness History:{} {}{}{}\n",
        ESC_BOLD,
        ESC_RESET,
        ESC_YELLOW,
        fitness_spark(&avg_int),
        ESC_RESET,
    ));

    // Parameters
    out.push_str(&format!(
        "\n  {}{}Parameters:{} Pop={} Tourn={} Xover={:.0}% Mut={:.0}% MaxDepth={}\n",
        ESC_DIM,
        ESC_WHITE,
        ESC_RESET,
        cfg.pop_size,
        cfg.tournament_size,
        cfg.crossover_rate * 100.0,
        cfg.mutation_rate * 100.0,
        cfg.max_tree_depth,
    ));

    // Grid
    out.push_str(&format!(
        "\n  {}{}Trail ({}●{} eaten  {}◆{} missed  {}·{} path):{}\n",
        ESC_BOLD,
        ESC_WHITE,
        ESC_GREEN,
        ESC_WHITE,
        ESC_RED,
        ESC_WHITE,
        ESC_DIM,
        ESC_WHITE,
        ESC_RESET,
    ));
    out.push_str(&render_grid(ant_state));

    // Best program (compact, limited lines)
    out.push_str(&format!(
        "\n  {}{}Best Program (depth={}, nodes={}):{}\n",
        ESC_BOLD, ESC_MAGENTA, best_depth, best_size, ESC_RESET
    ));
    let mut tree_str = String::new();
    pretty_tree(best_tree, 4, "", &mut tree_str);
    // Limit to 15 lines
    let lines: Vec<&str> = tree_str.lines().take(15).collect();
    for line in &lines {
        out.push_str(line);
        out.push('\n');
    }
    if tree_str.lines().count() > 15 {
        out.push_str(&format!(
            "    {}... ({} more nodes){}\n",
            ESC_DIM,
            best_size - 15,
            ESC_RESET
        ));
    }

    out.push('\n');

    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let _ = handle.write_all(out.as_bytes());
    let _ = handle.flush();
}

// ─── Main Evolution Loop ─────────────────────────────────────────────────────

fn main() {
    let cfg = parse_args();
    let mut rng = StdRng::from_entropy();

    // Clear screen
    print!("{}{}", ESC_CLEAR, ESC_HOME);
    println!(
        "\n  {}{}Initialising population of {} individuals...{}",
        ESC_BOLD, ESC_CYAN, cfg.pop_size, ESC_RESET
    );
    let _ = io::stdout().flush();

    let mut population = init_population(&mut rng, &cfg);
    let mut best_ever: Option<Node> = None;
    let mut best_ever_raw: usize = 0;

    let mut history: Vec<usize> = Vec::new();
    let mut avg_history: Vec<f64> = Vec::new();

    let start_time = Instant::now();

    print!("{}", ESC_CLEAR);

    for gen in 0..=cfg.max_generations {
        // Evaluate
        let raw_scores: Vec<usize> = population.iter().map(|t| raw_fitness(t, &cfg)).collect();
        let adj_scores: Vec<f64> = population.iter().map(|t| fitness(t, &cfg)).collect();

        let gen_best_idx = raw_scores
            .iter()
            .enumerate()
            .max_by_key(|&(_, &v)| v)
            .unwrap()
            .0;
        let gen_best_raw = raw_scores[gen_best_idx];
        let gen_avg_raw: f64 = raw_scores.iter().sum::<usize>() as f64 / cfg.pop_size as f64;
        let gen_avg_size: f64 = population.iter().map(|t| t.size() as f64).sum::<f64>() / cfg.pop_size as f64;

        if gen_best_raw > best_ever_raw {
            best_ever_raw = gen_best_raw;
            best_ever = Some(population[gen_best_idx].clone());
        }

        history.push(best_ever_raw);
        avg_history.push(gen_avg_raw);

        let best = best_ever.as_ref().unwrap();
        let (_, ant_state) = evaluate(best, &cfg);

        render_dashboard(
            gen,
            best_ever_raw,
            gen_avg_raw,
            best.size(),
            best.depth(),
            gen_avg_size,
            start_time.elapsed().as_secs_f64(),
            &history,
            &avg_history,
            &ant_state,
            best,
            &cfg,
        );

        // Check for solution
        if best_ever_raw >= FOOD_COUNT {
            println!(
                "\n  {}{}🎉  Perfect solution found at generation {}!  🎉{}",
                ESC_BOLD, ESC_GREEN, gen, ESC_RESET
            );
            println!(
                "  {}Steps used by best ant: {}{}\n",
                ESC_DIM, ant_state.steps, ESC_RESET
            );
            break;
        }

        if gen == cfg.max_generations {
            println!(
                "\n  {}{}Reached maximum generations. Best: {}/{}{}",
                ESC_BOLD, ESC_YELLOW, best_ever_raw, FOOD_COUNT, ESC_RESET
            );
            break;
        }

        // ── Build next generation ──

        // Sort by adjusted fitness for elitism
        let mut indices: Vec<usize> = (0..cfg.pop_size).collect();
        indices.sort_by(|&a, &b| adj_scores[b].partial_cmp(&adj_scores[a]).unwrap());

        let mut new_pop: Vec<Node> = Vec::with_capacity(cfg.pop_size);

        // Elitism
        for &i in indices.iter().take(cfg.elitism) {
            new_pop.push(population[i].clone());
        }

        // Fill rest
        while new_pop.len() < cfg.pop_size {
            let r: f64 = rng.gen();
            if r < cfg.crossover_rate {
                let p1 = tournament_select(&population, &adj_scores, &mut rng, &cfg);
                let p2 = tournament_select(&population, &adj_scores, &mut rng, &cfg);
                let (c1, c2) = crossover(p1, p2, &mut rng, &cfg);
                new_pop.push(c1);
                if new_pop.len() < cfg.pop_size {
                    new_pop.push(c2);
                }
            } else if r < cfg.crossover_rate + cfg.mutation_rate {
                let p = tournament_select(&population, &adj_scores, &mut rng, &cfg);
                new_pop.push(mutate(p, &mut rng, &cfg));
            } else {
                // Reproduction
                let p = tournament_select(&population, &adj_scores, &mut rng, &cfg);
                new_pop.push(p.clone());
            }
        }

        new_pop.truncate(cfg.pop_size);
        population = new_pop;
    }

    // Final summary
    if let Some(ref best) = best_ever {
        println!("  {}{}Final best program:{}", ESC_BOLD, ESC_CYAN, ESC_RESET);
        println!("  {}\n", best);
    }
}
