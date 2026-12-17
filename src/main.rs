mod ast;
mod parser;
mod typecheck;
mod codegen;

use std::env;
use std::process;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn print_usage() {
    eprintln!("AtomTensor Compiler v0.2");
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

    // 1. Parse
    let ast = parser::Parser::parse_file(&input).map_err(|e| format!("Parse failed: {}", e))?;

    // 2. Type-check + build autograd graphs
    let (_env, graphs) = typecheck::typecheck_program(&ast).map_err(|e| format!("Type check failed: {}", e))?;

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
            codegen::compile_program(&graphs, &output_path).map_err(|e| format!("Codegen failed: {}", e))?;
            println!("C source emitted to: {}", output_path);
        }
        _ => {
            eprintln!("Unknown emit target: {}", emit);
            process::exit(1);
        }
    }

    Ok(())
}

fn run_repl(verbose: bool) -> Result<()> {
    println!("AtomTensor REPL v0.2 (type 'exit' to quit)");
    println!("Commands: model, train, infer, print, help");
    
    loop {
        print!("atc> ");
        std::io::Write::flush(&mut std::io::stdout())?;
        
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        let line = line.trim();
        
        if line.is_empty() {
            continue;
        }
        if line == "exit" || line == "quit" {
            println!("Goodbye!");
            break;
        }
        if line == "help" {
            println!("  model Name: field1: Tensor[...], field2: Tensor[...]");
            println!("  train: ... (training loop)");
            println!("  infer: ... (inference only)");
            println!("  print(x) - print tensor");
            println!("  exit/quit - exit REPL");
            continue;
        }
        
        println!("REPL: Parsing '{}' (not yet implemented)", line);
    }
    
    Ok(())
}