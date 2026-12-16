mod ast;
mod parser;
mod typecheck;
mod codegen;

use anyhow::{Context, Result};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(name = "atc", version = "0.2.0", about = "AtomTensor Compiler v0.2")]
struct Cli {
    /// Input .at file (or use --repl for interactive mode)
    #[arg(default_value = "")]
    input: String,

    /// Emit mode: ast, c, or llvm
    #[arg(short, long, default_value = "c")]
    emit: String,

    /// Output file path
    #[arg(short, long)]
    output: Option<String>,

    /// Run REPL mode
    #[arg(long)]
    repl: bool,

    /// Run inference only (no training)
    #[arg(long)]
    infer: bool,

    /// Show verbose output
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.repl {
        return run_repl(cli.verbose);
    }

    if cli.input.is_empty() {
        anyhow::bail!("Input file required (or use --repl)");
    }

    // 1. Parse
    let ast = parser::Parser::parse_file(&cli.input).context("Parse failed")?;

    // 2. Type-check + build autograd graphs
    let (_env, graphs) = typecheck::typecheck_program(&ast).context("Type check failed")?;

    // 3. Emit
    let output_path = cli.output.clone().unwrap_or_else(|| {
        let default = cli.input.replace(".at", ".c");
        default
    });

    match cli.emit.as_str() {
        "ast" => {
            for node in &ast {
                println!("{:#?}", node);
            }
        }
        "c" | "llvm" => {
            codegen::compile_program(&graphs, &output_path).context("Codegen failed")?;
            println!("C source emitted to: {}", output_path);
        }
        _ => {
            anyhow::bail!("Unknown emit target: {}", cli.emit);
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