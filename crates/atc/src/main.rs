use std::env;
use std::process;
use std::io::{self, Write};
use std::fs;

use atc_ast::*;
use atc_parser::Parser;
use atc_typecheck::typecheck_program;
use atc_codegen::compile_program;
use rustyline::{Editor, error::ReadlineError, Helper};
use rustyline::completion::Completer;
use rustyline::validate::Validator;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn print_usage() {
    eprintln!("AtomTensor Compiler v0.3");
    eprintln!("Usage: atc [OPTIONS] <input.at>");
    eprintln!("Options:");
    eprintln!("  -e, --emit <MODE>    Emit mode: ast, c (default: c)");
    eprintln!("  -o, --output <FILE>  Output file path");
    eprintln!("  --repl               Run REPL mode");
    eprintln!("  --infer              Run inference only");
    eprintln!("  -v, --verbose        Show verbose output");
    eprintln!("  -h, --help           Show this help");
}

fn parse_args() -> (String, String, Option<String>, bool, bool, bool) {
    let args: Vec<String> = env::args().collect();
    let mut input = String::new();
    let mut emit = String::from("c");
    let mut output = None;
    let mut repl = false;
    let mut infer = false;
    let mut verbose = false;
    
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "-e" | "--emit" => {
                i += 1;
                if i < args.len() {
                    emit = args[i].clone();
                }
            }
            "-o" | "--output" => {
                i += 1;
                if i < args.len() {
                    output = Some(args[i].clone());
                }
            }
            "--repl" => repl = true,
            "--infer" => infer = true,
            "-v" | "--verbose" => verbose = true,
            arg if !arg.starts_with('-') => {
                input = arg.to_string();
            }
            _ => {}
        }
        i += 1;
    }
    
    (input, emit, output, repl, infer, verbose)
}

fn main() -> Result<()> {
    let (input, emit, output, repl, _infer, verbose) = parse_args();

    if repl {
        return run_repl(verbose);
    }

    if input.is_empty() {
        print_usage();
        process::exit(1);
    }

    // 1. Parse (with import resolution)
    let ast = load_program(&input).map_err(|e| format!("Parse failed: {}", e))?;

    // 2. Type-check + build autograd graphs
    let (_env, graphs) = typecheck_program(&ast).map_err(|e| format!("Type check failed: {}", e))?;

    // 3. Emit
    let output_path = output.unwrap_or_else(|| {
        let default = input.replace(".at", ".c");
        default
    });

    match emit.as_str() {
        "ast" => {
            for node in &ast {
                println!("{:#?}", node);
            }
        }
        "c" => {
            compile_program(&graphs, &output_path).map_err(|e| format!("Codegen failed: {}", e))?;
            println!("C source emitted to: {}", output_path);
        }
        _ => {
            eprintln!("Unknown emit target: {}", emit);
            process::exit(1);
        }
    }

    Ok(())
}

// Simple candidate type implementing rustyline's Candidate trait
struct SimpleCandidate(String);
impl rustyline::completion::Candidate for SimpleCandidate {
    fn display(&self) -> &str {
        &self.0
    }
    fn replacement(&self) -> &str {
        &self.0
    }
}

struct REPLCompleter {
    keywords: Vec<&'static str>,
}

impl Helper for REPLCompleter {}
impl Completer for REPLCompleter {
    type Candidate = SimpleCandidate;
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &rustyline::Context<'_>,
    ) -> std::result::Result<(usize, Vec<SimpleCandidate>), ReadlineError> {
        let start = line[..pos].rfind(' ').map(|i| i + 1).unwrap_or(0);
        let word = &line[start..pos];
        let matches: Vec<SimpleCandidate> = self
            .keywords
            .iter()
            .filter(|k| k.starts_with(word))
            .map(|k| SimpleCandidate(k.to_string()))
            .collect();
        Ok((start, matches))
    }
}
impl Validator for REPLCompleter {}
impl Highlighter for REPLCompleter {}
impl Hinter for REPLCompleter {
    type Hint = String;
    fn hint(&self, _line: &str, _pos: usize, _ctx: &rustyline::Context<'_>) -> Option<Self::Hint> {
        None
    }
}

fn run_repl(_verbose: bool) -> Result<()> {
    let completer = REPLCompleter {
        keywords: vec![
            "model", "train", "infer", "forward", "backward", "return",
            "for", "in", "if", "load_csv", "relu", "sigmoid", "tanh",
            "dropout", "softmax", "cross_entropy", "adam", "sgd", "save",
            "load", "print", "opt_step", "mse", "accuracy", "argmax", "argmin",
            "sum", "range", "exit", "quit", "help", "clear",
        ],
    };

    let mut rl = Editor::<REPLCompleter, rustyline::history::DefaultHistory>::new()?;
    rl.set_helper(Some(completer));

    let history_file = ".atc_history";
    let _ = rl.load_history(history_file);

    println!("AtomTensor REPL v0.3+ (type 'exit' or 'quit' to quit, 'help' for commands)");
    println!("Supports: model, train, infer blocks, expressions, and statements");
    println!("Multi-line input: enter blank line to execute, 'clear' to reset buffer");
    println!("Tab-completion: keywords and commands");
    println!();

    let mut buffer = String::new();
    let mut indent_level: i32 = 0;

    loop {
        let prompt = if buffer.is_empty() { "atc> " } else { "...> " };
        let readline = rl.readline(prompt);
        match readline {
            Ok(line) => {
                if !line.trim().is_empty() {
                    rl.add_history_entry(line.as_str());
                }
                let line = line.trim_end(); // keep leading spaces for indent detection

                if line == "exit" || line == "quit" {
                    println!("Goodbye!");
                    break;
                }
                if line == "help" {
                    println!("Commands:");
                    println!("  model Name: field1: Tensor[f32, (M, N)], ...");
                    println!("  train(): ...");
                    println!("  infer(): ...");
                    println!("  print(x) - print tensor");
                    println!("  clear    - clear current buffer");
                    println!("  exit/quit - exit REPL");
                    println!("");
                    println!("Multi-line: type statements, blank line executes buffer");
                    continue;
                }
                if line == "clear" {
                    buffer.clear();
                    indent_level = 0;
                    println!("Buffer cleared");
                    continue;
                }

                // Track indentation for multi-line blocks
                let trimmed = line.trim_start();
                let spaces = line.len() - trimmed.len();

                if !trimmed.is_empty() {
                    buffer.push_str(line);
                    buffer.push('\n');

                    // Simple indent tracking for blocks ending with :
                    if trimmed.ends_with(':') {
                        indent_level += 1;
                    }
                }

                // Execute on blank line when we have content and no pending indent
                if trimmed.is_empty() && !buffer.trim().is_empty() && indent_level == 0 {
                    let result = execute_buffer(&buffer, _verbose);
                    match result {
                        Ok(_) => {},
                        Err(e) => eprintln!("Error: {}", e),
                    }
                    buffer.clear();
                } else if trimmed.is_empty() && indent_level > 0 {
                    // Blank line inside indented block - continue
                } else if !trimmed.is_empty() && indent_level > 0 && spaces == 0 {
                    // Dedent detected
                    indent_level = indent_level.saturating_sub(1);
                }
            }
            Err(ReadlineError::Interrupted) => {
                println!("^C");
                continue;
            }
            Err(ReadlineError::Eof) => {
                println!("Goodbye!");
                break;
            }
            Err(err) => {
                eprintln!("Error: {:?}", err);
                break;
            }
        }
    }

    let _ = rl.save_history(history_file);
    Ok(())
}

/// Load and parse a .at program, recursively resolving `import "file.at"`
/// directives. Returns a flat `Vec<TopLevel>` with all imported items inlined
/// before the importing file's own items.
///
/// `import` paths are resolved relative to the directory of the *importing*
/// file. A cycle-detection set prevents infinite recursion.
fn load_program(
    entry: &str,
) -> std::result::Result<Vec<atc_ast::TopLevel>, Box<dyn std::error::Error>> {
    let mut visited: std::collections::HashSet<std::path::PathBuf> =
        std::collections::HashSet::new();
    let items = expand_file(entry, &mut visited)?;
    Ok(items)
}

fn expand_file(
    path: &str,
    visited: &mut std::collections::HashSet<std::path::PathBuf>,
) -> std::result::Result<Vec<atc_ast::TopLevel>, Box<dyn std::error::Error>> {
    let canonical = std::path::Path::new(path)
        .canonicalize()
        .unwrap_or_else(|_| std::path::PathBuf::from(path));
    if !visited.insert(canonical.clone()) {
        return Err(format!(
            "circular import: {} is already being processed",
            canonical.display()
        )
        .into());
    }

    let top_level = Parser::parse_file(path)?;

    let mut result: Vec<atc_ast::TopLevel> = Vec::new();
    for item in top_level {
        match item {
            atc_ast::TopLevel::Import(ref p) => {
                // Resolve relative to the directory of the importing file
                let resolved = std::path::Path::new(path)
                    .parent()
                    .map(|dir| dir.join(p))
                    .unwrap_or_else(|| std::path::PathBuf::from(p));
                let sub = expand_file(&resolved.display().to_string(), visited)?;
                result.extend(sub);
            }
            other => result.push(other),
        }
    }
    Ok(result)
}

fn execute_buffer(source: &str, verbose: bool) -> Result<()> {
    // Write to temp file
    let temp_at = "repl_temp.at";
    fs::write(temp_at, source)?;
    
    // Parse
    let ast = match Parser::parse_file(temp_at) {
        Ok(ast) => ast,
        Err(e) => {
            eprintln!("Parse error: {}", e);
            return Ok(());
        }
    };
    
    // Type-check
    let (_env, graphs) = match typecheck_program(&ast) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Type error: {}", e);
            return Ok(());
        }
    };
    
    // Emit C
    let temp_c = "repl_temp.c";
    compile_program(&graphs, temp_c)?;
    
    // Compile with GCC
    let output_exe = if cfg!(windows) { "repl_temp.exe" } else { "repl_temp" };
    let gcc_status = std::process::Command::new("gcc")
        .args(["-Os", "-flto", "-s", "-I", "runtime", temp_c, "runtime/at_runtime.c", "-o", output_exe, "-lm"])
        .status()?;
    
    if !gcc_status.success() {
        eprintln!("Compilation failed");
        return Ok(());
    }
    
    // Run
    let run_status = std::process::Command::new(format!("./{}", output_exe))
        .status()?;
    
    if !run_status.success() {
        eprintln!("Execution failed (exit code: {:?})", run_status.code());
    }
    
    // Cleanup temp files
    let _ = fs::remove_file(temp_at);
    let _ = fs::remove_file(temp_c);
    let _ = fs::remove_file(output_exe);
    
    Ok(())
}