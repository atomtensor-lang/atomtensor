mod ast;
mod parser;
mod typecheck;
mod codegen;

use anyhow::{Context, Result};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(name = "atc", version = "0.1.0", about = "AtomTensor Compiler")]
struct Cli {
    /// Input .at file
    input: String,

    /// Emit mode: ast, c, or llvm
    #[arg(short, long, default_value = "c")]
    emit: String,

    /// Output file path
    #[arg(short, long)]
    output: Option<String>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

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
