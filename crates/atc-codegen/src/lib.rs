use std::fs::File;
use std::io::Write;
use atc_typecheck::{AutogradGraph, AutogradOp, AutogradNode};
use atc_ast::{Shape, Dim, DType};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn compile_program(graphs: &[AutogradGraph], output: &str) -> Result<()> {
    let mut out = File::create(output).map_err(|e| format!("failed to create C output file: {}", e))?;
    
    writeln!(out, "#include \"at.h\"")?;
    writeln!(out, "#include <stdio.h>")?;
    writeln!(out, "#include <stdlib.h>")?;
    writeln!(out, "#include <string.h>\n")?;
    writeln!(out, "#include <math.h>\n")?;
    
    writeln!(out, "int main() {{")?;
    writeln!(out, "    at_simd_init(); // Detect SIMD (AVX2/NEON) at startup")?;
    writeln!(out, "    Arena* arena = at_arena_new(1024 * 1024 * 1024);")?;
    writeln!(out, "    size_t N_dim = 0; // Will be set from data load")?;
    
    // Process each graph (train/infer block)
    for (graph_idx, graph) in graphs.iter().enumerate() {
        writeln!(out, "\n    // ========== Graph {} (train/infer) ==========", graph_idx)?;
        
        // Single pass: emit nodes in order, handling loops and special calls
        emit_graph(&mut out, graph)?;
        
        // Note: Final output printing is handled by print() calls in the program
    }
    
    writeln!(out, "    at_arena_free(arena);")?;
    writeln!(out, "    return 0;")?;
    writeln!(out, "}}")?;
    
    Ok(())
}

fn emit_graph(out: &mut File, graph: &AutogradGraph) -> Result<()> {
    let mut idx = 0;
    while idx < graph.nodes.len() {
        let node = &graph.nodes[idx];
        
        match &node.op {
            AutogradOp::LoopStart { iter_name, start, end } => {
                // Find matching LoopEnd
                let mut depth = 1;
                let mut loop_end_idx = idx + 1;
                while loop_end_idx < graph.nodes.len() && depth > 0 {
                    match &graph.nodes[loop_end_idx].op {
                        AutogradOp::LoopStart { .. } => depth += 1,
                        AutogradOp::LoopEnd => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 { break; }
                    loop_end_idx += 1;
                }
                
                // Emit loop start
                writeln!(out, "    for (int {} = {}; {} < {}; {}++) {{", iter_name, start, iter_name, end, iter_name)?;
                // Assign loop variable tensor each iteration (Variable node is idx-1)
                writeln!(out, "    t{}.data[0] = (float){};", idx - 1, iter_name)?;
                
                // Emit loop body
                emit_graph_range(out, graph, idx + 1, loop_end_idx)?;
                
                // Emit loop end
                writeln!(out, "    }}")?;
                
                idx = loop_end_idx + 1;
            }
            AutogradOp::CondStart { cond_idx } => {
                // Find matching ElseStart/CondEnd respecting nesting depth.
                let mut depth = 1;
                let mut else_idx: Option<usize> = None;
                let mut cond_end_idx = idx + 1;
                while cond_end_idx < graph.nodes.len() && depth > 0 {
                    match &graph.nodes[cond_end_idx].op {
                        AutogradOp::CondStart { .. } => depth += 1,
                        AutogradOp::ElseStart if depth == 1 => else_idx = Some(cond_end_idx),
                        AutogradOp::CondEnd => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 { break; }
                    cond_end_idx += 1;
                }
                writeln!(out, "    if (t{}.data[0] != 0.0f) {{", cond_idx)?;
                if let Some(e) = else_idx {
                    emit_graph_range(out, graph, idx + 1, e)?;
                    writeln!(out, "    }} else {{")?;
                    emit_graph_range(out, graph, e + 1, cond_end_idx)?;
                } else {
                    emit_graph_range(out, graph, idx + 1, cond_end_idx)?;
                }
                writeln!(out, "    }}")?;
                idx = cond_end_idx + 1;
            }
            AutogradOp::Call { name } if name.ends_with(".backward") => {
                let loss_idx = node.inputs[0];
                emit_backward_pass(out, graph, loss_idx, idx)?;
                idx += 1;
            }
            AutogradOp::Call { name } if name.starts_with("opt_step.") => {
                let model_name = name.strip_prefix("opt_step.").unwrap_or("m");
                emit_opt_step(out, graph, model_name, idx)?;
                idx += 1;
            }
            _ => {
                emit_node(out, graph, idx, node)?;
                idx += 1;
            }
        }
    }
    Ok(())
}

fn emit_graph_range(out: &mut File, graph: &AutogradGraph, start_idx: usize, end_idx: usize) -> Result<()> {
    let mut idx = start_idx;
    while idx < end_idx {
        let node = &graph.nodes[idx];
        
        match &node.op {
            AutogradOp::LoopStart { iter_name, start, end } => {
                // Find matching LoopEnd
                let mut depth = 1;
                let mut loop_end_idx = idx + 1;
                while loop_end_idx < end_idx && depth > 0 {
                    match &graph.nodes[loop_end_idx].op {
                        AutogradOp::LoopStart { .. } => depth += 1,
                        AutogradOp::LoopEnd => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 { break; }
                    loop_end_idx += 1;
                }
                
                writeln!(out, "        for (int {} = {}; {} < {}; {}++) {{", iter_name, start, iter_name, end, iter_name)?;
                writeln!(out, "        t{}.data[0] = (float){};", idx - 1, iter_name)?;
                emit_graph_range(out, graph, idx + 1, loop_end_idx)?;
                writeln!(out, "        }}")?;
                
                idx = loop_end_idx + 1;
            }
            AutogradOp::CondStart { cond_idx } => {
                // Find matching ElseStart/CondEnd respecting nesting depth.
                let mut depth = 1;
                let mut else_idx: Option<usize> = None;
                let mut cond_end_idx = idx + 1;
                while cond_end_idx < end_idx && depth > 0 {
                    match &graph.nodes[cond_end_idx].op {
                        AutogradOp::CondStart { .. } => depth += 1,
                        AutogradOp::ElseStart if depth == 1 => else_idx = Some(cond_end_idx),
                        AutogradOp::CondEnd => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 { break; }
                    cond_end_idx += 1;
                }
                writeln!(out, "        if (t{}.data[0] != 0.0f) {{", cond_idx)?;
                if let Some(e) = else_idx {
                    emit_graph_range(out, graph, idx + 1, e)?;
                    writeln!(out, "        }} else {{")?;
                    emit_graph_range(out, graph, e + 1, cond_end_idx)?;
                } else {
                    emit_graph_range(out, graph, idx + 1, cond_end_idx)?;
                }
                writeln!(out, "        }}")?;
                idx = cond_end_idx + 1;
            }
            AutogradOp::Call { name } if name.ends_with(".backward") => {
                let loss_idx = node.inputs[0];
                emit_backward_pass(out, graph, loss_idx, idx)?;
                idx += 1;
            }
            AutogradOp::Call { name } if name.starts_with("opt_step.") => {
                let model_name = name.strip_prefix("opt_step.").unwrap_or("m");
                emit_opt_step(out, graph, model_name, idx)?;
                idx += 1;
            }
            _ => {
                emit_node(out, graph, idx, node)?;
                idx += 1;
            }
        }
    }
    Ok(())
}

fn emit_node(out: &mut File, graph: &AutogradGraph, node_idx: usize, node: &AutogradNode) -> Result<()> {
    match &node.op {
        AutogradOp::Variable(name) => {
            // Input/parameter - declare tensor, load or init
            if name.starts_with("w") || name.starts_with("b") {
                // Model parameter - allocate and init
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                writeln!(out, "    // Init param {} with Glorot/Xavier uniform (1D bias / 2D weight)", name)?;
                writeln!(out, "    {{")?;
                writeln!(out, "        size_t t{}_numel = 1, t{}_fan_in = 1, t{}_fan_out = 1;", node_idx, node_idx, node_idx)?;
                writeln!(out, "        for (int _d = 0; _d < t{}.ndim; _d++) t{}_numel *= t{}.shape[_d];", node_idx, node_idx, node_idx)?;
                writeln!(out, "        if (t{}.ndim >= 2) {{ t{}_fan_in = t{}.shape[0]; t{}_fan_out = t{}.shape[t{}.ndim - 1]; }} else {{ t{}_fan_in = t{}.shape[0]; t{}_fan_out = 1; }}", node_idx, node_idx, node_idx, node_idx, node_idx, node_idx, node_idx, node_idx, node_idx)?;
                writeln!(out, "        float t{}_xscale = sqrtf(6.0f / (float)(t{}_fan_in + t{}_fan_out));", node_idx, node_idx, node_idx)?;
                writeln!(out, "        for (int i = 0; i < (int)t{}_numel; i++) t{}.data[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * t{}_xscale;", node_idx, node_idx, node_idx)?;
                writeln!(out, "    }}")?;
            } else {
                // Other variable (e.g., data) - declare struct but defer data allocation if symbolic dims
                // load_csv will allocate the actual data
                let has_symbolic = node.shape.0.iter().any(|d| matches!(d, Dim::Symbolic(_)));
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                if has_symbolic {
                    // Defer data allocation - just set shape, load_csv will allocate
                    writeln!(out, "    t{}.shape = (size_t*)at_arena_alloc(arena, {} * sizeof(size_t));", node_idx, node.shape.0.len())?;
                    for (i, dim) in node.shape.0.iter().enumerate() {
                        match dim {
                            Dim::Fixed(n) => writeln!(out, "    t{}.shape[{}] = {};", node_idx, i, n)?,
                            Dim::Symbolic(s) => writeln!(out, "    t{}.shape[{}] = 0; // symbolic: {}, will be set by load_csv", node_idx, i, s)?,
                        }
                    }
                    writeln!(out, "    t{}.ndim = {};", node_idx, node.shape.0.len())?;
                    writeln!(out, "    // Data will be allocated by load_csv")?;
                } else {
                    emit_shape_init(out, node_idx, &node.shape)?;
                }
            }
        }
        AutogradOp::Literal(val) => {
            writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
            emit_shape_init(out, node_idx, &node.shape)?;
            writeln!(out, "    t{}.data[0] = {:.1}f;", node_idx, val)?;
        }
        AutogradOp::MatMul => {
            if node.inputs.len() == 2 {
                let lhs = node.inputs[0];
                let rhs = node.inputs[1];
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                writeln!(out, "    at_matmul(&t{}, &t{}, &t{}, arena);", lhs, rhs, node_idx)?;
            }
        }
        AutogradOp::Add | AutogradOp::Sub | AutogradOp::Mul | AutogradOp::Div | AutogradOp::Mod => {
            if node.inputs.len() == 2 {
                let lhs = node.inputs[0];
                let rhs = node.inputs[1];
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                let op = match node.op { 
                    AutogradOp::Add => "at_add", 
                    AutogradOp::Sub => "at_sub", 
                    AutogradOp::Mul => "at_mul", 
                    AutogradOp::Div => "at_div",
                    AutogradOp::Mod => "at_mod",
                    _ => unreachable!() 
                };
                writeln!(out, "    {}(&t{}, &t{}, &t{}, arena);", op, lhs, rhs, node_idx)?;
            }
        }
        AutogradOp::Lt | AutogradOp::Gt | AutogradOp::Le | AutogradOp::Ge | AutogradOp::Eq | AutogradOp::Ne => {
            if node.inputs.len() == 2 {
                let lhs = node.inputs[0];
                let rhs = node.inputs[1];
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                let op = match node.op { 
                    AutogradOp::Lt => "at_lt",
                    AutogradOp::Gt => "at_gt",
                    AutogradOp::Le => "at_le",
                    AutogradOp::Ge => "at_ge",
                    AutogradOp::Eq => "at_eq",
                    AutogradOp::Ne => "at_ne",
                    _ => unreachable!() 
                };
                writeln!(out, "    {}(&t{}, &t{}, &t{}, arena);", op, lhs, rhs, node_idx)?;
            }
        }
        AutogradOp::And | AutogradOp::Or => {
            if node.inputs.len() == 2 {
                let lhs = node.inputs[0];
                let rhs = node.inputs[1];
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                let op = match node.op { 
                    AutogradOp::And => "at_and",
                    AutogradOp::Or => "at_or",
                    _ => unreachable!() 
                };
                writeln!(out, "    {}(&t{}, &t{}, &t{}, arena);", op, lhs, rhs, node_idx)?;
            }
        }
        AutogradOp::Slice { axis, start, end } => {
            if node.inputs.len() == 1 {
                let input = node.inputs[0];
                writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                if *axis == 0 {
                    writeln!(out, "    // Slice axis=0 (row slice) - contiguous alias", )?;
                    writeln!(out, "    t{}.data = t{}.data; // slice view (alias data)", node_idx, input)?;
                } else {
                    writeln!(out, "    // Slice axis=1 (col slice) - strided copy", )?;
                    writeln!(out, "    at_slice_copy(&t{}, &t{}, {}, {}, {}, arena);", input, node_idx, axis, start, end)?;
                }
            }
        }
        AutogradOp::Call { name } => {
            match name.as_str() {
                "load_csv" => {
                    // Don't pre-allocate data — at_load_csv allocates its own buffer
                    // Only set shape so the tensor metadata is valid
                    writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                    writeln!(out, "    t{}.shape = (size_t*)at_arena_alloc(arena, 2 * sizeof(size_t));", node_idx)?;
                    writeln!(out, "    t{}.shape[0] = 0; t{}.shape[1] = 0;", node_idx, node_idx)?;
                    writeln!(out, "    t{}.ndim = 2;", node_idx)?;
                    let fname = match node.inputs.first() {
                        Some(&inp) => match &graph.nodes[inp].op {
                            AutogradOp::LiteralStrVal(s) => s.clone(),
                            _ => "mnist.csv".to_string(),
                        },
                        None => "mnist.csv".to_string(),
                    };
                    writeln!(out, "    at_load_csv(\"{}\", &t{});", fname, node_idx)?;
                    writeln!(out, "    N_dim = t{}.shape[0]; // Number of samples", node_idx)?;
                }
                "relu" => {
                    if node.inputs.len() == 1 {
                        let input = node.inputs[0];
                        writeln!(out, "    Tensor t{} = t{}; // relu in-place", node_idx, input)?;
                        writeln!(out, "    at_relu(&t{});", node_idx)?;
                    }
                }
                "sigmoid" => {
                    if node.inputs.len() == 1 {
                        let input = node.inputs[0];
                        writeln!(out, "    Tensor t{} = t{}; // sigmoid in-place", node_idx, input)?;
                        writeln!(out, "    at_sigmoid(&t{});", node_idx)?;
                    }
                }
                "tanh" => {
                    if node.inputs.len() == 1 {
                        let input = node.inputs[0];
                        writeln!(out, "    Tensor t{} = t{}; // tanh in-place", node_idx, input)?;
                        writeln!(out, "    at_tanh(&t{});", node_idx)?;
                    }
                }
                "dropout" => {
                    if node.inputs.len() == 2 {
                        let input = node.inputs[0];
                        let mut p: f32 = 0.5;
                        if let AutogradOp::Literal(v) = graph.nodes[node.inputs[1]].op {
                            p = v as f32;
                        }
                        writeln!(out, "    Tensor t{} = t{}; // dropout in-place", node_idx, input)?;
                        writeln!(out, "    Tensor t{}_mask = {{0}}; // dropout mask", node_idx)?;
                        writeln!(out, "    at_dropout(&t{}, {:.6}f, &t{}_mask, arena);", node_idx, p, node_idx)?;
                    }
                }
                "softmax" => {
                    if node.inputs.len() == 1 {
                        let input = node.inputs[0];
                        writeln!(out, "    Tensor t{} = t{}; // softmax in-place", node_idx, input)?;
                        writeln!(out, "    at_softmax(&t{});", node_idx)?;
                    }
                }
                "cross_entropy" => {
                    if node.inputs.len() == 2 {
                        let y_hat = node.inputs[0];
                        let y = node.inputs[1];
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_cross_entropy(&t{}, &t{}, &t{});", y_hat, y, node_idx)?;
                    }
                }
                "mse" => {
                    if node.inputs.len() == 2 {
                        let y_hat = node.inputs[0];
                        let y = node.inputs[1];
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_mse(&t{}, &t{}, &t{});", y_hat, y, node_idx)?;
                    }
                }
                "sum" => {
                    if node.inputs.len() >= 1 {
                        let inp = node.inputs[0];
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_sum(&t{}, &t{});", inp, node_idx)?;
                    }
                }
                "argmax" => {
                    if node.inputs.len() >= 2 {
                        let data = node.inputs[0];
                        let axis = match &graph.nodes[node.inputs[1]].op {
                            AutogradOp::Literal(v) => *v as i32,
                            _ => 1,
                        };
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_argmax(&t{}, {}, &t{});", data, axis, node_idx)?;
                    }
                }
                "argmin" => {
                    if node.inputs.len() >= 2 {
                        let data = node.inputs[0];
                        let axis = match &graph.nodes[node.inputs[1]].op {
                            AutogradOp::Literal(v) => *v as i32,
                            _ => 1,
                        };
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_argmin(&t{}, {}, &t{});", data, axis, node_idx)?;
                    }
                }
                "range" => {
                    if node.inputs.len() >= 2 {
                        let start = match &graph.nodes[node.inputs[0]].op {
                            AutogradOp::Literal(v) => *v as i32,
                            _ => 0,
                        };
                        let end = match &graph.nodes[node.inputs[1]].op {
                            AutogradOp::Literal(v) => *v as i32,
                            _ => 10,
                        };
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_range({}, {}, &t{});", start, end, node_idx)?;
                    }
                }
                "accuracy" => {
                    if node.inputs.len() == 2 {
                        let y_hat = node.inputs[0];
                        let y = node.inputs[1];
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_accuracy(&t{}, &t{}, &t{});", y_hat, y, node_idx)?;
                    }
                }
                "tensor_lit" => {
                    if node.inputs.len() > 0 {
                        let first = node.inputs[0];
                        writeln!(out, "    Tensor t{} = t{}; // tensor lit", node_idx, first)?;
                    }
                }
                // Quantization helpers (inference/export only; no backward arms)
                "quantize_i8" => {
                    if node.inputs.len() == 1 {
                        let input = node.inputs[0];
                        let ndim = node.shape.0.len();
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        writeln!(out, "    t{}.ndim = {};", node_idx, ndim)?;
                        writeln!(out, "    t{}.shape = (size_t*)at_arena_alloc(arena, {} * sizeof(size_t));", node_idx, ndim)?;
                        writeln!(out, "    for (int _i = 0; _i < {}; _i++) t{}.shape[_i] = t{}.shape[_i];", ndim, node_idx, input)?;
                        // Allocate numel+1: the last element stores the per-tensor
                        // scale so dequantize_i8(q) needs no companion tensor.
                        writeln!(out, "    size_t t{}_n = 1; for (int _i = 0; _i < {}; _i++) t{}_n *= t{}.shape[_i];", node_idx, ndim, node_idx, node_idx)?;
                        writeln!(out, "    t{}.data = (float*)at_arena_alloc(arena, (t{}_n + 1) * sizeof(float));", node_idx, node_idx)?;
                        // Hidden companion scalar holding the per-tensor scale.
                        writeln!(out, "    Tensor t{}_scale = {{0}};", node_idx)?;
                        writeln!(out, "    t{}_scale.shape = (size_t*)at_arena_alloc(arena, sizeof(size_t));", node_idx)?;
                        writeln!(out, "    t{}_scale.shape[0] = 1;", node_idx)?;
                        writeln!(out, "    t{}_scale.ndim = 1;", node_idx)?;
                        writeln!(out, "    t{}_scale.data = (float*)at_arena_alloc(arena, sizeof(float));", node_idx)?;
                        writeln!(out, "    at_quantize_i8(&t{}, &t{}, &t{}_scale);", input, node_idx, node_idx)?;
                    }
                }
                "dequantize_i8" => {
                    if node.inputs.len() == 1 {
                        let q = node.inputs[0];
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_dequantize_i8_auto(&t{}, &t{});", q, node_idx)?;
                    }
                }
                "matmul_i8" => {
                    if node.inputs.len() == 2 {
                        let a = node.inputs[0];
                        let b = node.inputs[1];
                        writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                        emit_shape_init(out, node_idx, &node.shape)?;
                        writeln!(out, "    at_matmul_i8(&t{}, &t{}, &t{});", a, b, node_idx)?;
                    }
                }
                "round_fp16" => {
                    if node.inputs.len() == 1 {
                        let input = node.inputs[0];
                        writeln!(out, "    Tensor t{} = t{}; // fp16 round in-place", node_idx, input)?;
                        writeln!(out, "    at_round_fp16(&t{});", node_idx)?;
                    }
                }
                "literal_str" => {
                    writeln!(out, "    Tensor t{} = {{0}};", node_idx)?;
                    writeln!(out, "    t{}.data = (float*)at_arena_alloc(arena, sizeof(float));", node_idx)?;
                    writeln!(out, "    t{}.shape = (size_t*)at_arena_alloc(arena, sizeof(size_t));", node_idx)?;
                    writeln!(out, "    t{}.shape[0] = 1;", node_idx)?;
                    writeln!(out, "    t{}.ndim = 1;", node_idx)?;
                    writeln!(out, "    t{}.data[0] = 0.0f;", node_idx)?;
                }
                "print" => {
                    if node.inputs.len() > 0 {
                        let input = node.inputs[0];
                        let in_shape = &graph.nodes[input].shape;
                        let numel: usize = in_shape.0.iter().filter_map(|d| match d { Dim::Fixed(x) => Some(*x), _ => None }).product();
                        let is_scalar = in_shape.0.is_empty() || (numel == 1 && in_shape.0.iter().all(|d| matches!(d, Dim::Fixed(1))));
                        if is_scalar {
                            // Bare scalar value (e.g. loss, accuracy) - easy to parse.
                            writeln!(out, "    printf(\"%.6f\\n\", t{}.data[0]);", input)?;
                        } else {
                            writeln!(out, "    at_print_tensor(&t{});", input)?;
                        }
                    }
                }
                "save" => {
                    let (path, names, idxs) = checkpoint_params(graph, node);
                    if idxs.is_empty() {
                        writeln!(out, "    // save(): no trainable params to save")?;
                    } else {
                        writeln!(out, "    // ========== Save checkpoint: {} ==========", path)?;
                        writeln!(out, "    const char *save_names[] = {{ {} }};",
                            names.iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(", "))?;
                        writeln!(out, "    Tensor save_params[] = {{ {} }};",
                            idxs.iter().map(|i| format!("t{}", i)).collect::<Vec<_>>().join(", "))?;
                        writeln!(out, "    at_model_save(\"{}\", save_names, save_params, {});", path, idxs.len())?;
                        writeln!(out, "    // ========== End Save ==========")?;
                    }
                }
                "load" => {
                    let (path, names, idxs) = checkpoint_params(graph, node);
                    if idxs.is_empty() {
                        writeln!(out, "    // load(): no trainable params to load")?;
                    } else {
                        writeln!(out, "    // ========== Load checkpoint: {} ==========", path)?;
                        writeln!(out, "    const char *load_names[] = {{ {} }};",
                            names.iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(", "))?;
                        writeln!(out, "    Tensor load_params[] = {{ {} }};",
                            idxs.iter().map(|i| format!("t{}", i)).collect::<Vec<_>>().join(", "))?;
                        writeln!(out, "    at_model_load(\"{}\", load_names, load_params, {});", path, idxs.len())?;
                        writeln!(out, "    // ========== End Load ==========")?;
                    }
                }
                "opt_step" => {
                    // opt_step(model) — Adam update for all model params
                    // Optional lr: opt_step(m, lr). Default 1e-3.
                    let mut lr: f32 = 0.001;
                    if node.inputs.len() > 1 {
                        if let AutogradOp::Literal(v) = graph.nodes[node.inputs[1]].op {
                            lr = v as f32;
                        }
                    }
                    writeln!(out, "        // ========== Adam Optimizer Step ==========")?;
                    writeln!(out, "        const float adam_lr = {:.6}f;", lr)?;
                    writeln!(out, "        static int adam_step = 0;")?;
                    writeln!(out, "        adam_step++;")?;
                    let mut emitted = 0;
                    for (n_idx, n) in graph.nodes.iter().enumerate() {
                        if let AutogradOp::Variable(vname) = &n.op {
                            if vname.starts_with("w") || vname.starts_with("b") {
                                let total: usize = n.shape.0.iter().filter_map(|d| match d { Dim::Fixed(x) => Some(*x), _ => None }).product();
                                writeln!(out, "        static Tensor t{}_m = {{0}};", n_idx)?;
                                writeln!(out, "        static Tensor t{}_v = {{0}};", n_idx)?;
                                writeln!(out, "        if (t{}_m.data == NULL) {{", n_idx)?;
                                writeln!(out, "            t{}_m.data = (float*)at_arena_alloc(arena, {} * sizeof(float));", n_idx, total)?;
                                writeln!(out, "            memset(t{}_m.data, 0, {} * sizeof(float));", n_idx, total)?;
                                writeln!(out, "            t{}_m.shape = t{}.shape; t{}_m.ndim = t{}.ndim;", n_idx, n_idx, n_idx, n_idx)?;
                                writeln!(out, "            t{}_v.data = (float*)at_arena_alloc(arena, {} * sizeof(float));", n_idx, total)?;
                                writeln!(out, "            memset(t{}_v.data, 0, {} * sizeof(float));", n_idx, total)?;
                                writeln!(out, "            t{}_v.shape = t{}.shape; t{}_v.ndim = t{}.ndim;", n_idx, n_idx, n_idx, n_idx)?;
                                writeln!(out, "        }}")?;
                                writeln!(out, "        at_adam_step(&t{}, &t{}_grad, &t{}_m, &t{}_v, adam_step, adam_lr, 0.9f, 0.999f, 1e-8f);", n_idx, n_idx, n_idx, n_idx)?;
                                emitted += 1;
                            }
                        }
                    }
                    writeln!(out, "        // ========== End Optimizer Step ==========")?;
                    if emitted == 0 {
                        writeln!(out, "    // opt_step: no params found")?;
                    }
                }
                _ => {
                    writeln!(out, "    // Unknown call: {} (inputs: {:?})", name, node.inputs)?;
                }
            }
        }
        AutogradOp::LiteralStrVal(_) => {
            // String literal (filename) — not a tensor; referenced by load_csv
        }
        AutogradOp::ModelRef { model_name } => {
            writeln!(out, "    // Model instance: {}", model_name)?;
        }
        AutogradOp::LoopStart { .. } | AutogradOp::LoopEnd
        | AutogradOp::CondStart { .. } | AutogradOp::ElseStart | AutogradOp::CondEnd => {
            // Handled by emit_graph
        }
        _ => {
            writeln!(out, "    // Unhandled op: {:?}", node.op)?;
        }
    }
    Ok(())
}

// Collects the path string literal (if any) plus all trainable params
// (Variable nodes named w*/b*) for save/load checkpoints.
fn checkpoint_params(graph: &AutogradGraph, node: &AutogradNode) -> (String, Vec<String>, Vec<usize>) {
    let path = node.inputs.iter().find_map(|&i| match &graph.nodes[i].op {
        AutogradOp::LiteralStrVal(s) => Some(s.clone()),
        _ => None,
    }).unwrap_or_else(|| "checkpoint.bin".to_string());

    let mut names = Vec::new();
    let mut idxs = Vec::new();
    for (n_idx, n) in graph.nodes.iter().enumerate() {
        if let AutogradOp::Variable(vname) = &n.op {
            if vname.starts_with('w') || vname.starts_with('b') {
                names.push(vname.clone());
                idxs.push(n_idx);
            }
        }
    }
    (path, names, idxs)
}

fn emit_backward_pass(out: &mut File, graph: &AutogradGraph, loss_idx: usize, _backward_call_idx: usize) -> Result<()> {
    writeln!(out, "        // ========== Reverse-mode Autograd Backward Pass ==========")?;
    
    // Compute reachable nodes from loss_idx by following inputs backwards
    let mut reachable = vec![false; graph.nodes.len()];
    let mut stack = vec![loss_idx];
    while let Some(idx) = stack.pop() {
        if reachable[idx] { continue; }
        reachable[idx] = true;
        let node = &graph.nodes[idx];
        for &input_idx in &node.inputs {
            stack.push(input_idx);
        }
    }
    
    // All reachable nodes produce tensors whose gradients may be referenced
    // in the reverse pass, so allocate gradients for all of them.
    let mut has_tensor = vec![false; graph.nodes.len()];
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        if reachable[node_idx] {
            has_tensor[node_idx] = true;
        }
    }
    
    // Allocate gradient tensors for nodes that have tensors and are reachable
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        if !has_tensor[node_idx] { continue; }
        
        let has_symbolic = node.shape.0.iter().any(|d| matches!(d, Dim::Symbolic(_)));
        let total: usize = node.shape.0.iter().filter_map(|d| match d { Dim::Fixed(n) => Some(*n), _ => None }).product();
        writeln!(out, "        Tensor t{}_grad = {{0}};", node_idx)?;
        if !has_symbolic {
            // Non-symbolic: allocate data and shape directly
            writeln!(out, "        t{}_grad.data = (float*)at_arena_alloc(arena, {} * sizeof(float));", node_idx, total)?;
            writeln!(out, "        memset(t{}_grad.data, 0, {} * sizeof(float));", node_idx, total)?;
            writeln!(out, "        t{}_grad.shape = (size_t*)at_arena_alloc(arena, {} * sizeof(size_t));", node_idx, node.shape.0.len())?;
            for (i, dim) in node.shape.0.iter().enumerate() {
                match dim {
                    Dim::Fixed(n) => writeln!(out, "        t{}_grad.shape[{}] = {};", node_idx, i, n)?,
                    Dim::Symbolic(s) => unreachable!(),
                }
            }
            writeln!(out, "        t{}_grad.ndim = {};", node_idx, node.shape.0.len())?;
        } else {
            // Symbolic: allocate data using N_dim (known at this point)
            writeln!(out, "        t{}_grad.data = (float*)at_arena_alloc(arena, {} * N_dim * sizeof(float));", node_idx, total)?;
            writeln!(out, "        memset(t{}_grad.data, 0, {} * N_dim * sizeof(float));", node_idx, total)?;
            writeln!(out, "        t{}_grad.shape = (size_t*)at_arena_alloc(arena, {} * sizeof(size_t));", node_idx, node.shape.0.len())?;
            for (i, dim) in node.shape.0.iter().enumerate() {
                match dim {
                    Dim::Fixed(n) => writeln!(out, "        t{}_grad.shape[{}] = {};", node_idx, i, n)?,
                    Dim::Symbolic(s) => writeln!(out, "        t{}_grad.shape[{}] = {}_dim;", node_idx, i, s)?,
                }
            }
            writeln!(out, "        t{}_grad.ndim = {};", node_idx, node.shape.0.len())?;
        }
    }
    
    // Set loss gradient to 1 (dL/dL = 1) - for scalar loss
    writeln!(out, "        t{}_grad.data[0] = 1.0f; // dL/dL = 1", loss_idx)?;
    
    // Traverse nodes in reverse topological order (skip loop markers), ONLY reachable nodes
    for node_idx in (0..graph.nodes.len()).rev() {
        if !reachable[node_idx] { continue; }
        let node = &graph.nodes[node_idx];
        
        match &node.op {
            AutogradOp::MatMul => {
                if node.inputs.len() == 2 {
                    let lhs = node.inputs[0];
                    let rhs = node.inputs[1];
                    // Allocate gradients for lhs and rhs if not already allocated
                    let lhs_shape = &graph.nodes[lhs].shape;
                    let rhs_shape = &graph.nodes[rhs].shape;
                    let lhs_has_symbolic = lhs_shape.0.iter().any(|d| matches!(d, Dim::Symbolic(_)));
                    let rhs_has_symbolic = rhs_shape.0.iter().any(|d| matches!(d, Dim::Symbolic(_)));
                    if lhs_has_symbolic {
                        let lhs_total: usize = lhs_shape.0.iter().filter_map(|d| match d { Dim::Fixed(n) => Some(*n), _ => None }).product();
                        writeln!(out, "        if (t{}_grad.data == NULL) {{", lhs)?;
                        writeln!(out, "            t{}_grad.data = (float*)at_arena_alloc(arena, {} * N_dim * sizeof(float));", lhs, lhs_total)?;
                        writeln!(out, "            memset(t{}_grad.data, 0, {} * N_dim * sizeof(float));", lhs, lhs_total)?;
                        writeln!(out, "        }}")?;
                    }
                    if rhs_has_symbolic {
                        let rhs_total: usize = rhs_shape.0.iter().filter_map(|d| match d { Dim::Fixed(n) => Some(*n), _ => None }).product();
                        writeln!(out, "        if (t{}_grad.data == NULL) {{", rhs)?;
                        writeln!(out, "            t{}_grad.data = (float*)at_arena_alloc(arena, {} * N_dim * sizeof(float));", rhs, rhs_total)?;
                        writeln!(out, "            memset(t{}_grad.data, 0, {} * N_dim * sizeof(float));", rhs, rhs_total)?;
                        writeln!(out, "        }}")?;
                    }
                    writeln!(out, "        // MatMul backward: t{} = t{} @ t{}", node_idx, lhs, rhs)?;
                    writeln!(out, "        at_matmul_grad(&t{}_grad, &t{}, &t{}, &t{}_grad, &t{}_grad, arena);", node_idx, lhs, rhs, lhs, rhs)?;
                }
            }
            AutogradOp::Call { name } => {
                match name.as_str() {
                    "relu" => {
                        if node.inputs.len() == 1 {
                            let input = node.inputs[0];
                            writeln!(out, "        // ReLU backward: t{} = relu(t{})", node_idx, input)?;
                            writeln!(out, "        at_relu_grad(&t{}_grad, &t{}, &t{}_grad);", node_idx, node_idx, input)?;
                        }
                    }
                    "sigmoid" => {
                        if node.inputs.len() == 1 {
                            let input = node.inputs[0];
                            writeln!(out, "        // Sigmoid backward: t{} = sigmoid(t{})", node_idx, input)?;
                            writeln!(out, "        at_sigmoid_grad(&t{}_grad, &t{}, &t{}_grad);", node_idx, node_idx, input)?;
                        }
                    }
                    "tanh" => {
                        if node.inputs.len() == 1 {
                            let input = node.inputs[0];
                            writeln!(out, "        // Tanh backward: t{} = tanh(t{})", node_idx, input)?;
                            writeln!(out, "        at_tanh_grad(&t{}_grad, &t{}, &t{}_grad);", node_idx, node_idx, input)?;
                        }
                    }
                    "dropout" => {
                        if node.inputs.len() >= 2 {
                            let input = node.inputs[0];
                            writeln!(out, "        // Dropout backward: t{} = dropout(t{})", node_idx, input)?;
                            writeln!(out, "        at_dropout_grad(&t{}_grad, &t{}_mask, &t{}_grad);", node_idx, node_idx, node_idx)?;
                        }
                    }
                    "softmax" => {
                        if node.inputs.len() == 1 {
                            let input = node.inputs[0];
                            // softmax is in-place: output = input, so node_idx == input
                            // softmax_grad(grad_out, softmax_output, grad_in)
                            writeln!(out, "        // Softmax backward: t{} = softmax(t{})", node_idx, input)?;
                            writeln!(out, "        at_softmax_grad(&t{}_grad, &t{}, &t{}_grad);", node_idx, node_idx, input)?;
                        }
                    }
                    "cross_entropy" => {
                        if node.inputs.len() == 2 {
                            let y_hat = node.inputs[0];
                            let y = node.inputs[1];
                            writeln!(out, "        // CrossEntropy backward: dL/dy_hat = (y_hat - y_onehot) / N")?;
                            writeln!(out, "        at_cross_entropy_grad(&t{}, &t{}, &t{}_grad);", y_hat, y, y_hat)?;
                        }
                    }
                    "mse" => {
                        if node.inputs.len() == 2 {
                            let y_hat = node.inputs[0];
                            let y = node.inputs[1];
                            writeln!(out, "        // MSE backward: dL/dy_hat = 2*(y_hat - y)/N")?;
                            writeln!(out, "        at_mse_grad(&t{}, &t{}, &t{}_grad);", y_hat, y, y_hat)?;
                        }
                    }
                    _ => {}
                }
            }
            AutogradOp::Slice { axis, start, end } => {
                if node.inputs.len() == 1 {
                    let input = node.inputs[0];
                    writeln!(out, "        // Slice backward: axis={}, start={}, end={}", axis, start, end)?;
                    writeln!(out, "        at_slice_grad(&t{}_grad, &t{}, &t{}_grad, {}, {}, {});", node_idx, input, input, axis, start, end)?;
                }
            }
            // Element-wise binary ops: accumulate grad into both inputs
            AutogradOp::Add | AutogradOp::Sub | AutogradOp::Mul | AutogradOp::Div => {
                if node.inputs.len() == 2 {
                    let a = node.inputs[0];
                    let b = node.inputs[1];
                    match node.op {
                        AutogradOp::Add => {
                            writeln!(out, "        // Add backward: t{} += t{}_grad", a, node_idx)?;
                            writeln!(out, "        at_accum_add(&t{}_grad, &t{}_grad, 1.0f);", node_idx, a)?;
                            writeln!(out, "        at_accum_add(&t{}_grad, &t{}_grad, 1.0f);", node_idx, b)?;
                        }
                        AutogradOp::Sub => {
                            writeln!(out, "        // Sub backward: t{} += t{}_grad; t{} -= t{}_grad", a, node_idx, b, node_idx)?;
                            writeln!(out, "        at_accum_add(&t{}_grad, &t{}_grad, 1.0f);", node_idx, a)?;
                            writeln!(out, "        at_accum_add(&t{}_grad, &t{}_grad, -1.0f);", node_idx, b)?;
                        }
                        AutogradOp::Mul => {
                            writeln!(out, "        // Mul backward: t{} += t{}_grad * t{}; t{} += t{}_grad * t{}", a, node_idx, b, b, node_idx, a)?;
                            writeln!(out, "        at_accum_mul(&t{}_grad, &t{}, &t{}_grad);", node_idx, b, a)?;
                            writeln!(out, "        at_accum_mul(&t{}_grad, &t{}, &t{}_grad);", node_idx, a, b)?;
                        }
                        AutogradOp::Div => {
                            writeln!(out, "        // Div backward: t{} += t{}_grad / t{}; t{} -= t{}_grad * t{} / t{}^2", a, node_idx, b, b, node_idx, a, b)?;
                            writeln!(out, "        at_div_backward(&t{}_grad, &t{}, &t{}, &t{}_grad, &t{}_grad);", node_idx, a, b, a, b)?;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            _ => {}
        }
    }
    
    writeln!(out, "        // ========== End Backward Pass ==========")?;
    Ok(())
}

fn emit_opt_step(out: &mut File, graph: &AutogradGraph, model_name: &str, opt_step_idx: usize) -> Result<()> {
    writeln!(out, "        // ========== Adam Optimizer Step ==========")?;

    // Optional learning rate: opt_step(m) defaults to 1e-3, opt_step(m, lr) uses lr.
    let mut lr: f32 = 0.001;
    if let Some(node) = graph.nodes.get(opt_step_idx) {
        if node.inputs.len() > 1 {
            if let AutogradOp::Literal(v) = graph.nodes[node.inputs[1]].op {
                lr = v as f32;
            }
        }
    }
    writeln!(out, "        const float adam_lr = {:.6}f;", lr)?;
    
    writeln!(out, "        static int adam_step_{} = 0;", model_name)?;
    writeln!(out, "        adam_step_{}++;", model_name)?;
    writeln!(out, "        int t = adam_step_{};", model_name)?;
    
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        if let AutogradOp::Variable(name) = &node.op {
            if name.starts_with("w") || name.starts_with("b") {
                writeln!(out, "        static Tensor t{}_m = {{0}};", node_idx)?;
                writeln!(out, "        static Tensor t{}_v = {{0}};", node_idx)?;
                writeln!(out, "        if (t{}_m.data == NULL) {{", node_idx)?;
                emit_shape_init(out, node_idx, &node.shape)?;
                writeln!(out, "            memset(t{}_m.data, 0, t{}_m.shape[0] * t{}_m.shape[1] * sizeof(float));", node_idx, node_idx, node_idx)?;
                writeln!(out, "            memset(t{}_v.data, 0, t{}_v.shape[0] * t{}_v.shape[1] * sizeof(float));", node_idx, node_idx, node_idx)?;
                writeln!(out, "        }}")?;
                writeln!(out, "        at_adam_step(&t{}, &t{}_grad, &t{}_m, &t{}_v, t, 0.001f, 0.9f, 0.999f, 1e-8f);", node_idx, node_idx, node_idx, node_idx)?;
            }
        }
    }
    
    writeln!(out, "        // ========== End Optimizer Step ==========")?;
    Ok(())
}

fn emit_shape_init(out: &mut File, tensor_idx: usize, shape: &Shape) -> Result<()> {
    let dims = &shape.0;
    if dims.is_empty() {
        writeln!(out, "    t{}.data = (float*)at_arena_alloc(arena, sizeof(float));", tensor_idx)?;
        writeln!(out, "    t{}.shape = (size_t*)at_arena_alloc(arena, sizeof(size_t));", tensor_idx)?;
        writeln!(out, "    t{}.shape[0] = 1;", tensor_idx)?;
        writeln!(out, "    t{}.ndim = 1;", tensor_idx)?;
        return Ok(());
    }
    
    // Compute total elements (product of fixed dims)
    let mut total = 1;
    let mut has_symbolic = false;
    for dim in dims {
        if let Dim::Fixed(n) = dim {
            total *= n;
        } else {
            has_symbolic = true;
        }
    }
    
    // Only multiply by N_dim if there are symbolic dims
    if has_symbolic {
        writeln!(out, "    t{}.data = (float*)at_arena_alloc(arena, {} * N_dim * sizeof(float));", tensor_idx, total)?;
    } else {
        writeln!(out, "    t{}.data = (float*)at_arena_alloc(arena, {} * sizeof(float));", tensor_idx, total)?;
    }
    writeln!(out, "    t{}.shape = (size_t*)at_arena_alloc(arena, {} * sizeof(size_t));", tensor_idx, dims.len())?;
    for (i, dim) in dims.iter().enumerate() {
        match dim {
            Dim::Fixed(n) => writeln!(out, "    t{}.shape[{}] = {};", tensor_idx, i, n)?,
            Dim::Symbolic(s) => writeln!(out, "    t{}.shape[{}] = {}_dim; // symbolic: {}", tensor_idx, i, s, s)?,
        }
    }
    writeln!(out, "    t{}.ndim = {};", tensor_idx, dims.len())?;
    Ok(())
}

pub fn required_runtime_ops() -> Vec<&'static str> {
    vec!["at_add", "at_sub", "at_mul", "at_div", "at_sub", "at_transpose"]
}