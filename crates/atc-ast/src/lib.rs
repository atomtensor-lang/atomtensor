#[derive(Debug, Clone, PartialEq)]
pub enum DType { F32, F16, I32 }

impl std::str::FromStr for DType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s { "f32" => Ok(DType::F32), "f16" => Ok(DType::F16), "i32" => Ok(DType::I32), _ => Err(format!("unknown dtype: {s}")) }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", match self { DType::F32 => "f32", DType::F16 => "f16", DType::I32 => "i32" })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Shape(pub Vec<Dim>);

#[derive(Debug, Clone, PartialEq)]
pub enum Dim { Fixed(usize), Symbolic(String) }

impl std::str::FromStr for Shape {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim_matches(|c| c == '(' || c == ')');
        if s.is_empty() { return Ok(Shape(vec![])); }
        Ok(Shape(s.split(',').map(|d| {
            let d = d.trim();
            if let Ok(n) = d.parse() { Dim::Fixed(n) } else { Dim::Symbolic(d.to_string()) }
        }).collect()))
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "({})", self.0.iter().map(|d| match d {
            Dim::Fixed(n) => n.to_string(),
            Dim::Symbolic(s) => s.clone(),
        }).collect::<Vec<_>>().join(", "))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Literal(f64),
    LiteralStr(String),
    Var(String),
    BinaryOp { left: Box<Expr>, op: BinOp, right: Box<Expr> },
    UnaryOp { op: UnaryOp, expr: Box<Expr> },
    Call { name: String, args: Vec<Expr> },
    TensorLit(Vec<Expr>),
    Index { base: String, indices: Vec<Slice> },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp { MatMul, Add, Sub, Mul, Div, Mod, Lt, Gt, Le, Ge, Eq, Ne, And, Or }

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryOp { Neg, Not }

#[derive(Debug, Clone, PartialEq)]
pub enum Slice { Range(Option<usize>, Option<usize>), Index(usize), Expr(Box<Expr>) }

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Assign { name: String, value: Expr },
    Return(Expr),
    Call(Expr),
    For { var: String, start: usize, end: usize, body: Vec<Stmt> },
    If { cond: Expr, then_body: Vec<Stmt>, else_body: Vec<Stmt> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Field { pub name: String, pub dtype: DType, pub shape: Shape }

#[derive(Debug, Clone, PartialEq)]
pub struct ModelDef { 
    pub name: String, 
    pub fields: Vec<Field>, 
    pub forward_param: Option<(String, DType, Shape)>,  // (name, dtype, shape)
    pub forward_return: Option<(DType, Shape)>,
    pub forward: Vec<Stmt> 
}

#[derive(Debug, Clone, PartialEq)]
pub enum TopLevel {
    Model(ModelDef),
    Train(Vec<Stmt>),
    Infer(Vec<Stmt>),
    /// `import "file.at"` — file path resolved relative to the importing file.
    Import(String),
}