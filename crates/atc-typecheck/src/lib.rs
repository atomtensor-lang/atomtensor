use std::collections::HashMap;
use atc_ast::{Stmt, Expr, DType, Shape, Dim, ModelDef, BinOp, UnaryOp, TopLevel, Slice, Field};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

macro_rules! bail {
    ($msg:expr) => { return Err($msg.into()) };
    ($fmt:expr, $($arg:tt)*) => { return Err(format!($fmt, $($arg)*).into()) };
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TypeEnv {
    pub vars: HashMap<String, (DType, Shape)>,
    pub models: HashMap<String, ModelDef>,
    pub symbolic_dims: HashMap<String, usize>,
    pub model_instances: HashMap<String, String>, // instance name -> model type name
    pub model_instance_params: HashMap<String, Vec<(String, usize)>>, // instance name -> [(field_name, node_idx)]
}

impl TypeEnv {
    pub fn new() -> Self {
        let mut env = Self { vars: HashMap::new(), models: HashMap::new(), symbolic_dims: HashMap::new(), model_instances: HashMap::new(), model_instance_params: HashMap::new() };
        env.add_builtin();
        env
    }

    fn add_builtin(&mut self) {
        self.vars.insert("load_csv".into(), (DType::F32, Shape(vec![Dim::Symbolic("N".into()), Dim::Fixed(785)])));
        self.vars.insert("mse".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("Adam".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("SGD".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("save".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("load".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("print".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("relu".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("sigmoid".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("softmax".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("tanh".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("dropout".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("cross_entropy".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("opt_step".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("accuracy".into(), (DType::F32, Shape(vec![Dim::Fixed(1)]))); // scalar output
    }

    pub fn register_model(&mut self, model: ModelDef) {
        self.models.insert(model.name.clone(), model);
    }

    pub fn get_model(&self, name: &str) -> Option<&ModelDef> {
        self.models.get(name)
    }

    pub fn register_model_instance(&mut self, instance_name: String, model_type: String) {
        self.model_instances.insert(instance_name, model_type);
    }

    pub fn get_model_instance(&self, instance_name: &str) -> Option<&String> {
        self.model_instances.get(instance_name)
    }

    pub fn register_model_instance_params(&mut self, instance_name: String, params: Vec<(String, usize)>) {
        self.model_instance_params.insert(instance_name, params);
    }

    pub fn get_model_instance_params(&self, instance_name: &str) -> Option<&Vec<(String, usize)>> {
        self.model_instance_params.get(instance_name)
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AutogradGraph {
    pub nodes: Vec<AutogradNode>,
    pub output: usize,
    pub loss_node: Option<usize>,  // Node index of the loss tensor for backward()
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AutogradNode {
    pub op: AutogradOp,
    pub inputs: Vec<usize>,
    pub shape: Shape,
    pub dtype: DType,
    pub grad_node: Option<usize>,  // Node index of gradient tensor for this node
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum AutogradOp {
    MatMul,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Transpose,
    LiteralStrVal(String),  // string literal (e.g. CSV path) carried into codegen
    Literal(f64),
    Variable(String),
    Call { name: String },
    Slice { axis: usize, start: isize, end: isize },  // Slice operation with parameters
    ModelRef { model_name: String },  // Model instance reference (e.g., "m")
    ModelCall { model_name: String, method: String },  // Model method call (e.g., "m.forward")
    LoopStart { iter_name: String, start: usize, end: usize },  // For loop start
    LoopEnd,  // For loop end
    CondStart { cond_idx: usize },  // If-statement start (condition node index)
    ElseStart,  // If-statement else branch start
    CondEnd,  // If-statement end
}

pub fn typecheck_program(program: &[TopLevel]) -> Result<(TypeEnv, Vec<AutogradGraph>)> {
    let mut env = TypeEnv::new();
    let mut graphs = Vec::new();

    for top in program {
        match top {
            TopLevel::Model(model) => {
                check_model(&mut env, model)?;
                env.register_model(model.clone());
            }
            TopLevel::Import(_) => {
                // Imports are resolved by load_program(); if encountered here,
                // ignore (defensive, since the pipeline normally flattens them).
            }
            TopLevel::Train(stmts) | TopLevel::Infer(stmts) => {
                let graph = build_autograd_graph(&mut env, stmts)?;
                graphs.push(graph);
            }
        }
    }
    Ok((env, graphs))
}

fn check_model(env: &mut TypeEnv, model: &ModelDef) -> Result<()> {
    let mut local = HashMap::new();
    for field in &model.fields {
        local.insert(field.name.clone(), (field.dtype.clone(), field.shape.clone()));
    }
    // Register forward parameter if exists
    if let Some((name, dtype, shape)) = &model.forward_param {
        local.insert(name.clone(), (dtype.clone(), shape.clone()));
    }
    for stmt in &model.forward {
        check_stmt(env, &mut local, stmt)?;
    }
    Ok(())
}

fn check_stmt(env: &mut TypeEnv, local: &mut HashMap<String, (DType, Shape)>, stmt: &Stmt) -> Result<()> {
    match stmt {
        Stmt::Assign { name, value } => {
            let (dtype, shape) = infer_expr(env, local, value)?;
            local.insert(name.clone(), (dtype, shape));
        }
        Stmt::Return(expr) => { infer_expr(env, local, expr)?; }
        Stmt::Call(expr) => { infer_expr(env, local, expr)?; }
        Stmt::For { var: _var, start: _start, end: _end, body } => {
            local.insert(_var.clone(), (DType::I32, Shape(vec![Dim::Fixed(1)])));
            for stmt in body { check_stmt(env, local, stmt)?; }
        }
        Stmt::If { cond, then_body, else_body } => {
            infer_expr(env, local, cond)?;
            for stmt in then_body { check_stmt(env, local, stmt)?; }
            for stmt in else_body { check_stmt(env, local, stmt)?; }
        }
    }
    Ok(())
}

fn infer_expr(env: &mut TypeEnv, local: &HashMap<String, (DType, Shape)>, expr: &Expr) -> Result<(DType, Shape)> {
    match expr {
        Expr::Literal(_) | Expr::LiteralStr(_) => Ok((DType::F32, Shape(vec![Dim::Fixed(1)]))),
        Expr::Var(name) => {
            if let Some((dt, sh)) = local.get(name) { Ok((dt.clone(), sh.clone())) }
            else if let Some((dt, sh)) = env.vars.get(name) { Ok((dt.clone(), sh.clone())) }
            else { bail!("unknown variable: {}", name) }
        }
        Expr::BinaryOp { left, op, right } => {
            let (dl, sl) = infer_expr(env, local, left)?;
            let (dr, sr) = infer_expr(env, local, right)?;
            if dl != dr { bail!("dtype mismatch: {} vs {}", dl, dr); }
            let shape = unify_shape_binop(op, &sl, &sr)?;
            Ok((dl, shape))
        }
        Expr::UnaryOp { op: _, expr } => {
            infer_expr(env, local, expr)
        }
        Expr::Call { name, args } => {
            for arg in args { infer_expr(env, local, arg)?; }
            if let Some(model) = env.get_model(name) {
                if args.len() == 1 {
                    if let Some(field) = model.fields.first() {
                        return Ok((field.dtype.clone(), field.shape.clone()));
                    }
                }
            }
            // Builtin functions with proper shape inference
            match name.as_str() {
                "relu" | "softmax" | "sigmoid" | "tanh" | "dropout" => {
                    // Element-wise: output shape = input shape (first arg)
                    if let Some(arg) = args.first() {
                        infer_expr(env, local, arg)
                    } else {
                        Ok((DType::F32, Shape(vec![Dim::Fixed(1)])))
                    }
                }
                // Quantization helpers: preserve shape (inference-only)
                "quantize_i8" | "dequantize_i8" | "round_fp16" => {
                    if let Some(arg) = args.first() {
                        infer_expr(env, local, arg)
                    } else {
                        Ok((DType::F32, Shape(vec![Dim::Fixed(1)])))
                    }
                }
                "matmul_i8" => {
                    // [M,K] x [K,N] -> [M,N] (per-tensor int8 quantization, inference-only)
                    if args.len() == 2 {
                        let (dl, sl) = infer_expr(env, local, &args[0])?;
                        let (_, sr) = infer_expr(env, local, &args[1])?;
                        if sl.0.len() != 2 || sr.0.len() != 2 {
                            bail!("matmul_i8 requires 2D tensors");
                        }
                        if sl.0[1] != sr.0[0] {
                            bail!("matmul_i8 shape mismatch: {:?} vs {:?}", sl.0, sr.0);
                        }
                        return Ok((dl, Shape(vec![sl.0[0].clone(), sr.0[1].clone()])));
                    }
                    Ok((DType::F32, Shape(vec![Dim::Fixed(1)])))
                }
                "cross_entropy" => {
                    // cross_entropy(y_hat, y_true) -> scalar loss
                    // y_hat: [N, C], y_true: [N, 1] -> output: [1]
                    Ok((DType::F32, Shape(vec![Dim::Fixed(1)])))
                }
                "load_csv" => {
                    // Returns 2D tensor [N, 785]
                    Ok((DType::F32, Shape(vec![Dim::Symbolic("N".into()), Dim::Fixed(785)])))
                }
                _ => Ok((DType::F32, Shape(vec![Dim::Fixed(1)]))),
            }
        }
        Expr::TensorLit(elems) => {
            for e in elems { infer_expr(env, local, e)?; }
            Ok((DType::F32, Shape(vec![Dim::Fixed(elems.len())])))
        }
        Expr::Index { base, indices } => {
            let (dt, sh) = if let Some((dt, sh)) = local.get(base) { (dt.clone(), sh.clone()) }
            else if let Some((dt, sh)) = env.vars.get(base) { (dt.clone(), sh.clone()) }
            else { bail!("unknown tensor: {}", base) };
            // Compute resulting shape from slice indices
            let mut new_dims = Vec::new();
            for (dim_idx, slice) in indices.iter().enumerate() {
                if dim_idx >= sh.0.len() { break; }
                let orig_dim = &sh.0[dim_idx];
                match slice {
                    Slice::Range(start, end) => {
                        let s = start.unwrap_or(0);
                        let e = end.unwrap_or(match *orig_dim { Dim::Fixed(n) => n, Dim::Symbolic(_) => 0 });
                        // If both start and end are None (full range), keep the original dimension
                        if start.is_none() && end.is_none() {
                            new_dims.push(orig_dim.clone());
                        } else if let (Dim::Fixed(_), Dim::Fixed(_)) = (orig_dim, orig_dim) {
                            new_dims.push(Dim::Fixed(e.saturating_sub(s)));
                        } else {
                            new_dims.push(orig_dim.clone());
                        }
                    }
                    Slice::Index(_) => {
                        // Single index reduces dimension
                    }
                    Slice::Expr(_) => {
                        new_dims.push(orig_dim.clone());
                    }
                }
            }
            // If no indices provided, keep remaining dimensions
            if indices.is_empty() && !sh.0.is_empty() {
                new_dims = sh.0.clone();
            } else if new_dims.len() < sh.0.len() {
                // Keep trailing dimensions that weren't sliced
                for i in indices.len()..sh.0.len() {
                    new_dims.push(sh.0[i].clone());
                }
            }
            Ok((dt, Shape(new_dims)))
        }
    }
}

fn unify_shape_binop(op: &BinOp, a: &Shape, b: &Shape) -> Result<Shape> {
    match op {
        BinOp::MatMul => {
            if a.0.len() != 2 || b.0.len() != 2 { bail!("matmul requires 2D tensors"); }
            let m = a.0[0].clone();
            let k1 = &a.0[1];
            let k2 = &b.0[0];
            let n = b.0[1].clone();
            if k1 != k2 { bail!("matmul shape mismatch: {:?} vs {:?}", k1, k2); }
            Ok(Shape(vec![m, n]))
        }
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
            // Numpy-style element-wise broadcasting
            broadcast_shape(a, b)
        }
        BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
            // Comparison ops broadcast then return scalar (reduction)
            let _ = broadcast_shape(a, b)?;
            Ok(Shape(vec![Dim::Fixed(1)]))
        }
        BinOp::And | BinOp::Or => {
            // Logical ops broadcast element-wise
            broadcast_shape(a, b)
        }
    }
}

/// Numpy-style broadcasting: align right, a dim is compatible if equal or one is 1.
fn broadcast_shape(a: &Shape, b: &Shape) -> Result<Shape> {
    let ad = &a.0;
    let bd = &b.0;
    let n = ad.len().max(bd.len());
    let mut out: Vec<Dim> = Vec::with_capacity(n);
    for i in 0..n {
        let da = if i < n - ad.len() { None } else { Some(&ad[i - (n - ad.len())]) };
        let db = if i < n - bd.len() { None } else { Some(&bd[i - (n - bd.len())]) };
        match (da, db) {
            (Some(x), None) => out.push(x.clone()),
            (None, Some(y)) => out.push(y.clone()),
            (Some(x), Some(y)) if x == y => out.push(x.clone()),
            (Some(Dim::Fixed(1)), Some(y)) => out.push(y.clone()),
            (Some(x), Some(Dim::Fixed(1))) => out.push(x.clone()),
            (Some(x), Some(y)) => bail!("broadcast not supported: {:?} vs {:?}", x, y),
            (None, None) => unreachable!(),
        }
    }
    Ok(Shape(out))
}

pub fn build_autograd_graph(env: &mut TypeEnv, stmts: &[Stmt]) -> Result<AutogradGraph> {
    let mut nodes = Vec::new();
    let mut var_map = HashMap::new();
    let mut loss_node = None;

    for stmt in stmts {
        build_stmt(env, &mut nodes, &mut var_map, stmt, &mut loss_node)?;
    }

    let output = var_map.values().last().copied().unwrap_or(0);
    Ok(AutogradGraph { nodes, output, loss_node })
}

fn build_stmt(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, stmt: &Stmt, loss_node: &mut Option<usize>) -> Result<()> {
    match stmt {
        Stmt::Assign { name, value } => {
            let idx = build_expr(env, nodes, var_map, loss_node, value)?;
            var_map.insert(name.clone(), idx);
            
            // Check if this is a model instantiation (e.g., m = MnistNet())
            if let Expr::Call { name: call_name, args } = value {
                if args.is_empty() {
                    if let Some(model) = env.get_model(call_name) {
                        // Clone fields to avoid borrow checker issues
                        let fields = model.fields.clone();
                        env.register_model_instance(name.clone(), call_name.clone());
                        // Create model parameter Variable nodes at instantiation time
                        let mut params = Vec::new();
                        for field in &fields {
                            let field_name = field.name.clone();
                            let param_idx = nodes.len();
                            nodes.push(AutogradNode { 
                                op: AutogradOp::Variable(field_name.clone()), 
                                inputs: vec![], 
                                shape: field.shape.clone(), 
                                dtype: field.dtype.clone(),
                                grad_node: None
                            });
                            params.push((field_name.clone(), param_idx));
                            // Also add to var_map for direct access (e.g., m.w1)
                            var_map.insert(format!("{}.{}", name, field.name), param_idx);
                        }
                        env.register_model_instance_params(name.clone(), params);
                    }
                }
            }
        }
        Stmt::Return(expr) => { build_expr(env, nodes, var_map, loss_node, expr)?; }
        Stmt::Call(expr) => { build_expr(env, nodes, var_map, loss_node, expr)?; }
        Stmt::For { var, start: _start, end: _end, body } => {
            // Register loop variable so Expr::Var(var) resolves inside the body
            let var_idx = nodes.len();
            nodes.push(AutogradNode {
                op: AutogradOp::Variable(var.clone()),
                inputs: vec![],
                shape: Shape(vec![Dim::Fixed(1)]),
                dtype: DType::I32,
                grad_node: None,
            });
            var_map.insert(var.clone(), var_idx);
            // Build loop body once (not unrolled) - emit LoopStart/LoopEnd markers
            let iter_name = var.clone();
            let idx_start = nodes.len();
            nodes.push(AutogradNode {
                op: AutogradOp::LoopStart { iter_name, start: *_start, end: *_end },
                inputs: vec![],
                shape: Shape(vec![]),
                dtype: DType::F32,
                grad_node: None,
            });
            for stmt in body {
                build_stmt(env, nodes, var_map, stmt, loss_node)?;
            }
            let idx_end = nodes.len();
            nodes.push(AutogradNode {
                op: AutogradOp::LoopEnd,
                inputs: vec![],
                shape: Shape(vec![]),
                dtype: DType::F32,
                grad_node: None,
            });
        }
        Stmt::If { cond, then_body, else_body } => {
            // Emit condition expression; its result node is the branch condition.
            let cond_idx = build_expr(env, nodes, var_map, loss_node, cond)?;
            nodes.push(AutogradNode {
                op: AutogradOp::CondStart { cond_idx },
                inputs: vec![],
                shape: Shape(vec![]),
                dtype: DType::F32,
                grad_node: None,
            });
            for stmt in then_body { build_stmt(env, nodes, var_map, stmt, loss_node)?; }
            nodes.push(AutogradNode {
                op: AutogradOp::ElseStart,
                inputs: vec![],
                shape: Shape(vec![]),
                dtype: DType::F32,
                grad_node: None,
            });
            for stmt in else_body { build_stmt(env, nodes, var_map, stmt, loss_node)?; }
            nodes.push(AutogradNode {
                op: AutogradOp::CondEnd,
                inputs: vec![],
                shape: Shape(vec![]),
                dtype: DType::F32,
                grad_node: None,
            });
        }
    }
    Ok(())
}

// Helper to extract slice parameters for gradient computation
fn extract_slice_params(indices: &[Slice], ndim: usize) -> (usize, isize, isize) {
    // For simple cases like data[:, 1:] or data[:, 0:1], find the first Range slice
    // that is NOT a full range (i.e., actually slices the dimension)
    for (dim_idx, slice) in indices.iter().enumerate() {
        if dim_idx >= ndim { break; }
        match slice {
            Slice::Range(start, end) => {
                // Skip full-range slices (start=None, end=None) like ":"
                if start.is_none() && end.is_none() {
                    continue;
                }
                let s = start.unwrap_or(0) as isize;
                // Use a large number to represent "to end" instead of -1
                let e = end.map(|e| e as isize).unwrap_or(i32::MAX as isize);
                return (dim_idx, s, e);
            }
            Slice::Index(k) => {
                // Single index: select one element along this dimension [k, k+1)
                return (dim_idx, *k as isize, (*k + 1) as isize);
            }
            Slice::Expr(_) => {}
        }
    }
    // Default: axis 0, full range
    (0, 0, i32::MAX as isize)
}

fn build_expr(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, loss_node: &mut Option<usize>, expr: &Expr) -> Result<usize> {
    match expr {
        Expr::Literal(v) => {
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::Literal(*v), inputs: vec![], shape: Shape(vec![Dim::Fixed(1)]), dtype: DType::F32, grad_node: None });
            Ok(idx)
        }
        Expr::Var(name) => {
            if let Some(&idx) = var_map.get(name) { Ok(idx) }
            else if let Some((dt, sh)) = env.vars.get(name) {
                let idx = nodes.len();
                nodes.push(AutogradNode { op: AutogradOp::Variable(name.clone()), inputs: vec![], shape: sh.clone(), dtype: dt.clone(), grad_node: None });
                Ok(idx)
            } else { bail!("unknown var: {}", name) }
        }
        Expr::BinaryOp { left, op, right } => {
            let l = build_expr(env, nodes, var_map, loss_node, left)?;
            let r = build_expr(env, nodes, var_map, loss_node, right)?;
            let op = match op {
                BinOp::MatMul => AutogradOp::MatMul,
                BinOp::Add => AutogradOp::Add,
                BinOp::Sub => AutogradOp::Sub,
                BinOp::Mul => AutogradOp::Mul,
                BinOp::Div => AutogradOp::Div,
                BinOp::Mod => AutogradOp::Mod,
                BinOp::Lt => AutogradOp::Lt,
                BinOp::Gt => AutogradOp::Gt,
                BinOp::Le => AutogradOp::Le,
                BinOp::Ge => AutogradOp::Ge,
                BinOp::Eq => AutogradOp::Eq,
                BinOp::Ne => AutogradOp::Ne,
                BinOp::And => AutogradOp::And,
                BinOp::Or => AutogradOp::Or,
            };
            let shape = unify_shape_autograd(&op, &nodes[l].shape, &nodes[r].shape)?;
            let dtype = nodes[l].dtype.clone();
            let idx = nodes.len();
            nodes.push(AutogradNode { op, inputs: vec![l, r], shape, dtype, grad_node: None });
            Ok(idx)
        }
        Expr::UnaryOp { op: _, expr } => {
            build_expr(env, nodes, var_map, loss_node, expr)
        }
        Expr::Call { name, args } => {
            // Pre-compute input indices for all args
            let mut input_idxs = Vec::new();
            for arg in args { input_idxs.push(build_expr(env, nodes, var_map, loss_node, arg)?); }
            
            // Check if this is a model method call (e.g., "m.forward", "loss.backward", "m.backward")
            if name.contains('.') {
                let parts: Vec<&str> = name.split('.').collect();
                if parts.len() == 2 {
                    let receiver = parts[0];
                    let method = parts[1];
                    
                    // Check if receiver is a model instance
                    if let Some(model_type) = env.get_model_instance(receiver).cloned() {
                        // Model method call - inline the method
                        return build_model_call(env, nodes, var_map, receiver, &model_type, method, args, loss_node);
                    }
                    // Check if receiver is a loss tensor and method is backward
                    if method == "backward" {
                        return build_backward_call(env, nodes, var_map, receiver, input_idxs, loss_node);
                    }
                    // Check if it's opt_step call
                    if method == "opt_step" {
                        return build_opt_step_call(env, nodes, var_map, receiver, input_idxs, loss_node);
                    }
                }
            }
            
            // Check if this is a model instantiation (e.g., "MnistNet()")
            if args.is_empty() {
                if env.get_model(name).is_some() {
                    // Register model instance - we need a variable name, but we don't have it here
                    // The assignment in build_stmt will handle registration
                    let idx = nodes.len();
                    nodes.push(AutogradNode { 
                        op: AutogradOp::ModelRef { model_name: name.clone() }, 
                        inputs: vec![], 
                        shape: Shape(vec![]), 
                        dtype: DType::F32,
                        grad_node: None
                    });
                    return Ok(idx);
                }
            }
            
            // Builtin functions - special-case known functions with specific return shapes
            let lit = |i: usize| -> Option<f64> {
                if i < nodes.len() {
                    if let AutogradOp::Literal(v) = &nodes[i].op { Some(*v) } else { None }
                } else { None }
            };
            let idx = nodes.len();
            let shape = if name == "matmul_i8" && input_idxs.len() == 2 {
                // [M,K] x [K,N] -> [M,N] (per-tensor int8 quantization, inference-only)
                let a = &nodes[input_idxs[0]].shape;
                let b = &nodes[input_idxs[1]].shape;
                if a.0.len() != 2 || b.0.len() != 2 {
                    bail!("matmul_i8 requires 2D tensors");
                }
                if a.0[1] != b.0[0] {
                    bail!("matmul_i8 shape mismatch: {:?} vs {:?}", a.0, b.0);
                }
                Shape(vec![a.0[0].clone(), b.0[1].clone()])
            } else {
            match name.as_str() {
                "load_csv" => Shape(vec![Dim::Symbolic("N".into()), Dim::Fixed(785)]),
                // Element-wise unary ops preserve shape
                "relu" | "softmax" | "gelu" | "sigmoid" | "tanh" | "dropout" => {
                    if let Some(&first_input) = input_idxs.first() {
                        nodes[first_input].shape.clone()
                    } else {
                        Shape(vec![Dim::Fixed(1)])
                    }
                }
                // Quantization helpers: preserve shape (inference-only)
                "quantize_i8" | "dequantize_i8" | "round_fp16" => {
                    if let Some(&first_input) = input_idxs.first() {
                        nodes[first_input].shape.clone()
                    } else {
                        Shape(vec![Dim::Fixed(1)])
                    }
                }
                "matmul_i8" => {
                    Shape(vec![Dim::Fixed(1)])
                }
                "sum" => Shape(vec![Dim::Fixed(1)]),
                "argmax" => {
                    // output = input shape with the axis dim removed (axis default 1)
                    let axis = input_idxs.get(1).and_then(|&i| lit(i)).unwrap_or(1.0) as usize;
                    if let Some(&first_input) = input_idxs.first() {
                        let is = &nodes[first_input].shape;
                        let mut od: Vec<Dim> = is.0.iter().enumerate()
                            .filter(|(d, _)| *d != axis)
                            .map(|(_, d)| d.clone())
                            .collect();
                        if od.is_empty() { od.push(Dim::Fixed(1)); }
                        Shape(od)
                    } else { Shape(vec![Dim::Fixed(1)]) }
                }
                "argmin" => {
                    // output = input shape with the axis dim removed (axis default 1)
                    let axis = input_idxs.get(1).and_then(|&i| lit(i)).unwrap_or(1.0) as usize;
                    if let Some(&first_input) = input_idxs.first() {
                        let is = &nodes[first_input].shape;
                        let mut od: Vec<Dim> = is.0.iter().enumerate()
                            .filter(|(d, _)| *d != axis)
                            .map(|(_, d)| d.clone())
                            .collect();
                        if od.is_empty() { od.push(Dim::Fixed(1)); }
                        Shape(od)
                    } else { Shape(vec![Dim::Fixed(1)]) }
                }
                "range" => {
                    let start = input_idxs.first().and_then(|&i| lit(i)).unwrap_or(0.0);
                    let end = input_idxs.get(1).and_then(|&i| lit(i)).unwrap_or(10.0);
                    Shape(vec![Dim::Fixed((end - start) as usize)])
                }
                _ => Shape(vec![Dim::Fixed(1)]),
            }
            };
            nodes.push(AutogradNode { op: AutogradOp::Call { name: name.clone() }, inputs: input_idxs, shape, dtype: DType::F32, grad_node: None });
            Ok(idx)
        }
        Expr::TensorLit(elems) => {
            let mut input_idxs = Vec::new();
            for e in elems { input_idxs.push(build_expr(env, nodes, var_map, loss_node, e)?); }
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::Call { name: "tensor_lit".into() }, inputs: input_idxs, shape: Shape(vec![Dim::Fixed(elems.len())]), dtype: DType::F32, grad_node: None });
            Ok(idx)
        }
        Expr::Index { base, indices } => {
            // Get the base tensor's shape and dtype
            let (dt, sh) = if let Some(&idx) = var_map.get(base) {
                let node = &nodes[idx];
                (node.dtype.clone(), node.shape.clone())
            } else if let Some((dt, sh)) = env.vars.get(base) {
                (dt.clone(), sh.clone())
            } else { bail!("unknown tensor: {}", base) };

            // Compute resulting shape from slice indices (same logic as infer_expr)
            let mut new_dims = Vec::new();
            for (dim_idx, slice) in indices.iter().enumerate() {
                if dim_idx >= sh.0.len() { break; }
                let orig_dim = &sh.0[dim_idx];
                match slice {
                    Slice::Range(start, end) => {
                        let s = start.unwrap_or(0);
                        let e = end.unwrap_or(match *orig_dim { Dim::Fixed(n) => n, Dim::Symbolic(_) => 0 });
                        // If both start and end are None (full range), keep the original dimension
                        if start.is_none() && end.is_none() {
                            new_dims.push(orig_dim.clone());
                        } else if let (Dim::Fixed(_), Dim::Fixed(_)) = (orig_dim, orig_dim) {
                            new_dims.push(Dim::Fixed(e.saturating_sub(s)));
                        } else {
                            new_dims.push(orig_dim.clone());
                        }
                    }
                    Slice::Index(_) => {
                        // Single index reduces dimension - skip this dim
                    }
                    Slice::Expr(_) => {
                        new_dims.push(orig_dim.clone());
                    }
                }
            }
            // Keep trailing dimensions that weren't sliced
            if new_dims.len() < sh.0.len() {
                for i in indices.len()..sh.0.len() {
                    new_dims.push(sh.0[i].clone());
                }
            }

            // Create a new node representing the sliced view
            // Extract slice parameters for gradient computation
            let (axis, start, end) = extract_slice_params(&indices, sh.0.len());
            let idx = nodes.len();
            nodes.push(AutogradNode { 
                op: AutogradOp::Slice { axis, start, end }, 
                inputs: vec![*var_map.get(base).unwrap_or(&0)], 
                shape: Shape(new_dims), 
                dtype: dt,
                grad_node: None
            });
            Ok(idx)
        }
        Expr::LiteralStr(s) => {
            // String literals (e.g., file paths) carried so codegen can emit them
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::LiteralStrVal(s.clone()), inputs: vec![], shape: Shape(vec![Dim::Fixed(1)]), dtype: DType::F32, grad_node: None });
            Ok(idx)
        }
    }
}

// Build model method call by inlining the model's forward body
fn build_model_call(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, receiver: &str, model_type: &str, method: &str, args: &[Expr], loss_node: &mut Option<usize>) -> Result<usize> {
    if method != "forward" {
        bail!("unknown model method: {}", method);
    }
    
    // Clone model data to avoid borrow checker issues
    let model = env.get_model(model_type).unwrap().clone();
    
    // Use pre-created model parameter nodes from instantiation
    if let Some(params) = env.get_model_instance_params(receiver) {
        for (field_name, param_idx) in params {
            // Add to var_map with unqualified name for forward body access
            var_map.insert(field_name.clone(), *param_idx);
        }
    }
    
    // Forward parameter - add without prefix (e.g., x)
    if let Some((param_name, _param_dtype, _param_shape)) = &model.forward_param {
        if let Some(arg) = args.first() {
            let arg_idx = build_expr(env, nodes, var_map, loss_node, arg)?;
            var_map.insert(param_name.clone(), arg_idx);
        }
    }
    
    // Build the forward body statements
    let mut last_idx = 0;
    for stmt in &model.forward {
        match stmt {
            Stmt::Assign { name, value } => {
                let idx = build_expr(env, nodes, var_map, loss_node, value)?;
                // Store in var_map without prefix (e.g., h1)
                var_map.insert(name.clone(), idx);
                last_idx = idx;
            }
            Stmt::Return(expr) => {
                last_idx = build_expr(env, nodes, var_map, loss_node, expr)?;
            }
            Stmt::Call(expr) => {
                last_idx = build_expr(env, nodes, var_map, loss_node, expr)?;
            }
            _ => {}
        }
    }
    
    Ok(last_idx)
}

// Build backward call - emits reverse-mode AD for the computation graph
fn build_backward_call(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, receiver: &str, _input_idxs: Vec<usize>, loss_node: &mut Option<usize>) -> Result<usize> {
    // Find the node for the receiver (loss tensor)
    let receiver_idx = var_map.get(receiver).copied().unwrap_or_else(|| {
        // If not in var_map, find the last node
        nodes.len().saturating_sub(1)
    });
    
    // Track the loss node for gradient computation
    *loss_node = Some(receiver_idx);
    
    // Emit backward pass by traversing the graph in reverse
    // For simplicity, we'll emit a placeholder node that the codegen will expand
    let idx = nodes.len();
    nodes.push(AutogradNode { 
        op: AutogradOp::Call { name: format!("{}.backward", receiver) }, 
        inputs: vec![receiver_idx], 
        shape: Shape(vec![]), 
        dtype: DType::F32,
        grad_node: None
    });
    Ok(idx)
}

// Build opt_step call - emits Adam updates for model parameters
fn build_opt_step_call(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, receiver: &str, _input_idxs: Vec<usize>, _loss_node: &mut Option<usize>) -> Result<usize> {
    // receiver should be the model instance name (e.g., "m")
    let idx = nodes.len();
    nodes.push(AutogradNode { 
        op: AutogradOp::Call { name: format!("opt_step.{}", receiver) }, 
        inputs: vec![], 
        shape: Shape(vec![]), 
        dtype: DType::F32,
        grad_node: None
    });
    Ok(idx)
}

fn unify_shape_autograd(op: &AutogradOp, a: &Shape, b: &Shape) -> Result<Shape> {
    match op {
        AutogradOp::MatMul => {
            if a.0.len() != 2 || b.0.len() != 2 { bail!("matmul requires 2D"); }
            let m = a.0[0].clone();
            let k1 = &a.0[1];
            let k2 = &b.0[0];
            let n = b.0[1].clone();
            if k1 != k2 { bail!("matmul k mismatch"); }
            Ok(Shape(vec![m, n]))
        }
        AutogradOp::Add | AutogradOp::Sub | AutogradOp::Mul | AutogradOp::Div => {
            // Numpy-style element-wise broadcasting
            broadcast_shape(a, b)
        }
        _ => Ok(a.clone()),
    }
}