use anyhow::{Result, bail};
use std::collections::HashMap;
use crate::ast::{Stmt, Expr, DType, Shape, Dim, ModelDef, BinOp, UnaryOp, TopLevel, Slice, Field};

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TypeEnv {
    pub vars: HashMap<String, (DType, Shape)>,
    pub models: HashMap<String, ModelDef>,
    pub symbolic_dims: HashMap<String, usize>,
}

impl TypeEnv {
    pub fn new() -> Self {
        let mut env = Self { vars: HashMap::new(), models: HashMap::new(), symbolic_dims: HashMap::new() };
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
        self.vars.insert("softmax".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("cross_entropy".into(), (DType::F32, Shape(vec![])));
        self.vars.insert("opt_step".into(), (DType::F32, Shape(vec![])));
    }

    pub fn register_model(&mut self, model: ModelDef) {
        self.models.insert(model.name.clone(), model);
    }

    pub fn get_model(&self, name: &str) -> Option<&ModelDef> {
        self.models.get(name)
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AutogradGraph {
    pub nodes: Vec<AutogradNode>,
    pub output: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AutogradNode {
    pub op: AutogradOp,
    pub inputs: Vec<usize>,
    pub shape: Shape,
    pub dtype: DType,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum AutogradOp {
    MatMul,
    Add,
    Sub,
    Mul,
    Div,
    Transpose,
    Literal(f64),
    Variable(String),
    Call { name: String },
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
                "relu" | "softmax" => {
                    // Element-wise: output shape = input shape (first arg)
                    if let Some(arg) = args.first() {
                        infer_expr(env, local, arg)
                    } else {
                        Ok((DType::F32, Shape(vec![Dim::Fixed(1)])))
                    }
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
                        let e = end.unwrap_or(match orig_dim { Dim::Fixed(n) => *n, Dim::Symbolic(_) => 0 });
                        if let (Dim::Fixed(_), Dim::Fixed(_)) = (orig_dim, orig_dim) {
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
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
            if a == b { Ok(a.clone()) } else { bail!("broadcast not yet supported: {:?} vs {:?}", a, b) }
        }
    }
}

pub fn build_autograd_graph(env: &mut TypeEnv, stmts: &[Stmt]) -> Result<AutogradGraph> {
    let mut nodes = Vec::new();
    let mut var_map = HashMap::new();

    for stmt in stmts {
        build_stmt(env, &mut nodes, &mut var_map, stmt)?;
    }

    let output = var_map.values().last().copied().unwrap_or(0);
    Ok(AutogradGraph { nodes, output })
}

fn build_stmt(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, stmt: &Stmt) -> Result<()> {
    match stmt {
        Stmt::Assign { name, value } => {
            let idx = build_expr(env, nodes, var_map, value)?;
            var_map.insert(name.clone(), idx);
        }
        Stmt::Return(expr) => { build_expr(env, nodes, var_map, expr)?; }
        Stmt::Call(expr) => { build_expr(env, nodes, var_map, expr)?; }
        Stmt::For { var: _var, start: _start, end: _end, body } => {
            for _ in *_start..*_end { for stmt in body { build_stmt(env, nodes, var_map, stmt)?; } }
        }
        Stmt::If { cond, then_body, else_body } => {
            build_expr(env, nodes, var_map, cond)?;
            for stmt in then_body { build_stmt(env, nodes, var_map, stmt)?; }
            for stmt in else_body { build_stmt(env, nodes, var_map, stmt)?; }
        }
    }
    Ok(())
}

fn build_expr(env: &mut TypeEnv, nodes: &mut Vec<AutogradNode>, var_map: &mut HashMap<String, usize>, expr: &Expr) -> Result<usize> {
    match expr {
        Expr::Literal(v) => {
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::Literal(*v), inputs: vec![], shape: Shape(vec![Dim::Fixed(1)]), dtype: DType::F32 });
            Ok(idx)
        }
        Expr::Var(name) => {
            if let Some(&idx) = var_map.get(name) { Ok(idx) }
            else if let Some((dt, sh)) = env.vars.get(name) {
                let idx = nodes.len();
                nodes.push(AutogradNode { op: AutogradOp::Variable(name.clone()), inputs: vec![], shape: sh.clone(), dtype: dt.clone() });
                Ok(idx)
            } else { bail!("unknown var: {}", name) }
        }
        Expr::BinaryOp { left, op, right } => {
            let l = build_expr(env, nodes, var_map, left)?;
            let r = build_expr(env, nodes, var_map, right)?;
            let op = match op { BinOp::MatMul => AutogradOp::MatMul, BinOp::Add => AutogradOp::Add, BinOp::Sub => AutogradOp::Sub, BinOp::Mul => AutogradOp::Mul, BinOp::Div => AutogradOp::Div };
            let shape = unify_shape_autograd(&op, &nodes[l].shape, &nodes[r].shape)?;
            let dtype = nodes[l].dtype.clone();
            let idx = nodes.len();
            nodes.push(AutogradNode { op, inputs: vec![l, r], shape, dtype });
            Ok(idx)
        }
        Expr::UnaryOp { op: _, expr } => {
            build_expr(env, nodes, var_map, expr)
        }
        Expr::Call { name, args } => {
            let mut input_idxs = Vec::new();
            for arg in args { input_idxs.push(build_expr(env, nodes, var_map, arg)?); }
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::Call { name: name.clone() }, inputs: input_idxs, shape: Shape(vec![Dim::Fixed(1)]), dtype: DType::F32 });
            Ok(idx)
        }
        Expr::TensorLit(elems) => {
            let mut input_idxs = Vec::new();
            for e in elems { input_idxs.push(build_expr(env, nodes, var_map, e)?); }
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::Call { name: "tensor_lit".into() }, inputs: input_idxs, shape: Shape(vec![Dim::Fixed(elems.len())]), dtype: DType::F32 });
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
                        let e = end.unwrap_or(match orig_dim { Dim::Fixed(n) => *n, Dim::Symbolic(_) => 0 });
                        if let (Dim::Fixed(_), Dim::Fixed(_)) = (orig_dim, orig_dim) {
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
            let idx = nodes.len();
            nodes.push(AutogradNode { 
                op: AutogradOp::Call { name: "slice".into() }, 
                inputs: vec![*var_map.get(base).unwrap_or(&0)], 
                shape: Shape(new_dims), 
                dtype: dt 
            });
            Ok(idx)
        }
        Expr::LiteralStr(_) => {
            // String literals (e.g., file paths) treated as scalar for type purposes
            let idx = nodes.len();
            nodes.push(AutogradNode { op: AutogradOp::Call { name: "literal_str".into() }, inputs: vec![], shape: Shape(vec![Dim::Fixed(1)]), dtype: DType::F32 });
            Ok(idx)
        }
    }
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
            if a == b { Ok(a.clone()) } else { bail!("broadcast not supported") }
        }
        _ => Ok(a.clone()),
    }
}