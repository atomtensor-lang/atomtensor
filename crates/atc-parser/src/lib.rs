use atc_ast::*;
use std::iter::Peekable;
use std::str::Chars;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

macro_rules! bail {
    ($msg:expr) => { return Err($msg.into()) };
    ($fmt:expr, $($arg:tt)*) => { return Err(format!($fmt, $($arg)*).into()) };
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Number(f64),
    String(String),
    // Keywords
    Model, Train, Infer, Forward, Backward, Tensor, F32, F16, I32,
    Return, For, In, If, LoadCsv, Relu, Softmax, CrossEntropy,
    Adam, Sgd, Save, Load, Print, OptStep, Mse, Tanh, Dropout, Import,
    // Symbols
    Colon, Arrow, Comma, Dot, DotDot, At, Plus, Minus, Star, Slash,
    LParen, RParen, LBracket, RBracket, LBrace, RBrace,
    LBracket2, RBracket2,
    Eq, Newline, Indent, Dedent, Eof,
    // New operators for v0.3
    Modulo, Lt, Gt, Le, Ge, EqEq, Neq, And, Or, Else,
}

struct Lexer<'a> {
    chars: Peekable<Chars<'a>>,
    line: usize,
    col: usize,
    indent_stack: Vec<usize>,
    pending_dedents: usize,
    pending_indent: Option<Token>,
    line_has_content: bool,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            chars: input.chars().peekable(),
            line: 1,
            col: 1,
            indent_stack: vec![0],
            pending_dedents: 0,
            pending_indent: None,
            line_has_content: false,
        }
    }

    fn next_token(&mut self) -> Result<Token> {
        if self.pending_dedents > 0 {
            self.pending_dedents -= 1;
            return Ok(Token::Dedent);
        }
        if let Some(tok) = self.pending_indent.take() {
            return Ok(tok);
        }

        self.skip_whitespace_and_comments()?;

        // Track whether this line has content (for synthesizing a terminating
        // Newline at EOF when the source ends mid-line). skip_whitespace stops
        // at non-whitespace (including '\n'), so if the peeked char is a
        // content char, this line has content.
        if matches!(self.chars.peek(), Some(c) if *c != '\n') {
            self.line_has_content = true;
        }

        let c = match self.chars.next() {
            Some(c) => c,
            None => {
                // Synthesize a terminating Newline when the source ends mid-line
                // (no trailing \n) so a final statement is parsed correctly.
                if self.line_has_content {
                    if let Some(token) = self.handle_indent()? {
                        self.pending_indent = Some(token);
                    }
                    self.line_has_content = false;
                    return Ok(Token::Newline);
                }
                // Flush entire indent stack to base (0) before EOF
                while self.indent_stack.len() > 1 {
                    self.indent_stack.pop();
                    self.pending_dedents += 1;
                }
                if self.pending_dedents > 0 {
                    self.pending_dedents -= 1;
                    return Ok(Token::Dedent);
                }
                return Ok(Token::Eof);
            }
        };

        match c {
            '\n' => {
                self.line += 1;
                self.col = 1;
                self.line_has_content = false;
                if let Some(token) = self.handle_indent()? {
                    self.pending_indent = Some(token);
                }
                Ok(Token::Newline)
            }
            ':' => Ok(Token::Colon),
            ',' => Ok(Token::Comma),
            '.' => {
                if self.chars.peek() == Some(&'.') {
                    self.chars.next();
                    Ok(Token::DotDot)
                } else {
                    Ok(Token::Dot)
                }
            }
            '@' => Ok(Token::At),
            '+' => Ok(Token::Plus),
            '-' => {
                if self.chars.peek() == Some(&'>') {
                    self.chars.next();
                    Ok(Token::Arrow)
                } else {
                    Ok(Token::Minus)
                }
            }
            '*' => Ok(Token::Star),
            '/' => Ok(Token::Slash),
            '%' => Ok(Token::Modulo),
            '<' => {
                if self.chars.peek() == Some(&'=') {
                    self.chars.next();
                    Ok(Token::Le)
                } else {
                    Ok(Token::Lt)
                }
            }
            '>' => {
                if self.chars.peek() == Some(&'=') {
                    self.chars.next();
                    Ok(Token::Ge)
                } else {
                    Ok(Token::Gt)
                }
            }
            '=' => {
                if self.chars.peek() == Some(&'=') {
                    self.chars.next();
                    Ok(Token::EqEq)
                } else {
                    Ok(Token::Eq)
                }
            }
            '!' => {
                if self.chars.peek() == Some(&'=') {
                    self.chars.next();
                    Ok(Token::Neq)
                } else {
                    bail!("unexpected character: '!' at {}:{}", self.line, self.col)
                }
            }
            '&' => {
                if self.chars.peek() == Some(&'&') {
                    self.chars.next();
                    Ok(Token::And)
                } else {
                    bail!("unexpected character: '&' at {}:{}", self.line, self.col)
                }
            }
            '|' => {
                if self.chars.peek() == Some(&'|') {
                    self.chars.next();
                    Ok(Token::Or)
                } else {
                    bail!("unexpected character: '|' at {}:{}", self.line, self.col)
                }
            }
            '(' => Ok(Token::LParen),
            ')' => Ok(Token::RParen),
            '[' => {
                if self.chars.peek() == Some(&'[') {
                    self.chars.next();
                    Ok(Token::LBracket2)
                } else {
                    Ok(Token::LBracket)
                }
            }
            ']' => {
                if self.chars.peek() == Some(&']') {
                    self.chars.next();
                    Ok(Token::RBracket2)
                } else {
                    Ok(Token::RBracket)
                }
            }
            '{' => Ok(Token::LBrace),
            '}' => Ok(Token::RBrace),
            '#' => {
                // Consume comment text to end of line (non-recursive: no desync of
                // pending_dedents/pending_indent). If a \n follows, process it
                // exactly like the '\n' arm so handle_indent() keeps the indent
                // stack in sync. EOF after a comment (no trailing newline) is safe.
                while let Some(&c) = self.chars.peek() {
                    if c == '\n' { break; }
                    self.chars.next();
                }
                if self.chars.peek() == Some(&'\n') {
                    self.chars.next();
                    self.line += 1;
                    self.col = 1;
                    self.line_has_content = false;
                    if let Some(token) = self.handle_indent()? {
                        self.pending_indent = Some(token);
                    }
                } else {
                    // Comment at EOF without trailing newline: reset so the EOF
                    // arm doesn't synthesize a second Newline on the next call.
                    self.line_has_content = false;
                }
                return Ok(Token::Newline);
            }
            c if c.is_ascii_digit() || (c == '-' && self.chars.peek().map(|&x| x.is_ascii_digit()).unwrap_or(false)) => {
                self.parse_number(c)
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                self.parse_ident(c)
            }
            '"' => {
                self.parse_string()
            }
            _ => bail!("unexpected character: '{}' at {}:{}", c, self.line, self.col),
        }
    }

    fn parse_string(&mut self) -> Result<Token> {
        let mut s = String::new();
        while let Some(&c) = self.chars.peek() {
            if c == '"' {
                self.chars.next();
                break;
            }
            if c == '\\' {
                self.chars.next();
                if let Some(&escaped) = self.chars.peek() {
                    match escaped {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        'r' => s.push('\r'),
                        '\\' => s.push('\\'),
                        '"' => s.push('"'),
                        _ => s.push(escaped),
                    }
                    self.chars.next();
                }
            } else {
                s.push(self.chars.next().unwrap());
            }
        }
        Ok(Token::String(s))
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<()> {
        while let Some(&c) = self.chars.peek() {
            if c == ' ' || c == '\t' || c == '\r' {
                self.chars.next();
                self.col += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn handle_indent(&mut self) -> Result<Option<Token>> {
        let mut spaces = 0;
        while let Some(&c) = self.chars.peek() {
            if c == ' ' {
                spaces += 1;
                self.chars.next();
            } else if c == '\t' {
                spaces += 4;
                self.chars.next();
            } else {
                break;
            }
        }

        // If the line is blank (only whitespace then newline/EOF), ignore for indentation tracking
        // This prevents spurious Dedent on blank lines inside indented blocks
        let next_char = self.chars.peek();
        if matches!(next_char, Some(&'\n') | None) {
            return Ok(None);
        }

        let current_indent = *self.indent_stack.last().unwrap_or(&0);

        if spaces > current_indent {
            self.indent_stack.push(spaces);
            return Ok(Some(Token::Indent));
        } else if spaces < current_indent {
            // Only dedent if we're inside a block (indent_stack has more than just the base)
            if self.indent_stack.len() > 1 {
                while let Some(&last) = self.indent_stack.last() {
                    if last <= spaces { break; }
                    self.indent_stack.pop();
                    self.pending_dedents += 1;
                }
            }
            if self.pending_dedents > 0 {
                self.pending_dedents -= 1; // compensate; will be returned on next call
                return Ok(Some(Token::Dedent));
            }
        }
        Ok(None)
    }

    fn parse_number(&mut self, first: char) -> Result<Token> {
        let mut s = String::new();
        s.push(first);
        while let Some(&c) = self.chars.peek() {
            if c.is_ascii_digit() {
                s.push(self.chars.next().unwrap());
            } else if c == '.' {
                // Check if next char is also '.' (range operator) — stop if so
                let mut peek_iter = self.chars.clone();
                peek_iter.next(); // consume first '.'
                if peek_iter.next() == Some('.') {
                    break; // don't consume the dot; let next_token handle DotDot
                }
                s.push(self.chars.next().unwrap());
            } else {
                break;
            }
        }
        Ok(Token::Number(s.parse()?))
    }

    fn parse_ident(&mut self, first: char) -> Result<Token> {
        let mut s = String::new();
        s.push(first);
        while let Some(&c) = self.chars.peek() {
            if c.is_ascii_alphanumeric() || c == '_' {
                s.push(self.chars.next().unwrap());
            } else {
                break;
            }
        }

        let token = match s.as_str() {
            "model" => Token::Model,
            "train" => Token::Train,
            "infer" => Token::Infer,
            "forward" => Token::Forward,
            "backward" => Token::Backward,
            "Tensor" => Token::Tensor,
            "f32" => Token::F32,
            "f16" => Token::F16,
            "i32" => Token::I32,
            "return" => Token::Return,
            "for" => Token::For,
            "in" => Token::In,
            "if" => Token::If,
            "load_csv" => Token::LoadCsv,
            "relu" => Token::Relu,
            "softmax" => Token::Softmax,
            "cross_entropy" => Token::CrossEntropy,
            "Adam" => Token::Adam,
            "SGD" => Token::Sgd,
            "save" => Token::Save,
            "load" => Token::Load,
            "print" => Token::Print,
            "opt_step" => Token::OptStep,
            "mse" => Token::Mse,
            "tanh" => Token::Tanh,
            "dropout" => Token::Dropout,
            "import" => Token::Import,
            "else" => Token::Else,
            _ => Token::Ident(s),
        };
        Ok(token)
    }
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn parse_file(path: &str) -> Result<Vec<TopLevel>> {
        let source = std::fs::read_to_string(path).map_err(|e| format!("read .at file: {}", e))?;
        let mut lexer = Lexer::new(&source);
        let mut tokens = Vec::new();

        loop {
            let token = lexer.next_token()?;
            let is_eof = matches!(token, Token::Eof);
            tokens.push(token);
            if is_eof { break; }
        }

        let mut parser = Parser { tokens, pos: 0 };
        parser.parse_program()
    }

    fn current(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.pos];
        self.pos += 1;
        tok
    }

    fn expect(&mut self, expected: Token) -> Result<()> {
        if std::mem::discriminant(self.current()) == std::mem::discriminant(&expected) {
            self.advance();
            Ok(())
        } else {
            bail!("expected {:?}, found {:?}", expected, self.current())
        }
    }

    fn parse_program(&mut self) -> Result<Vec<TopLevel>> {
        let mut items = Vec::new();
        while !matches!(self.current(), Token::Eof) {
            items.push(self.parse_top_level()?);
        }
        Ok(items)
    }

    fn parse_top_level(&mut self) -> Result<TopLevel> {
        // Skip whitespace tokens at top level
        while matches!(self.current(), Token::Newline | Token::Indent | Token::Dedent) {
            self.advance();
        }

        match self.current() {
            Token::Model => {
                self.advance();
                Ok(TopLevel::Model(self.parse_model()?))
            }
            Token::Train => {
                self.advance();
                self.expect(Token::LParen)?;
                self.expect(Token::RParen)?;
                self.expect(Token::Colon)?;
                self.expect(Token::Newline)?;
                self.expect(Token::Indent)?;
                let stmts = self.parse_block()?;
                self.expect(Token::Dedent)?;
                Ok(TopLevel::Train(stmts))
            }
            Token::Infer => {
                self.advance();
                self.expect(Token::LParen)?;
                self.expect(Token::RParen)?;
                self.expect(Token::Colon)?;
                self.expect(Token::Newline)?;
                self.expect(Token::Indent)?;
                let stmts = self.parse_block()?;
                self.expect(Token::Dedent)?;
                Ok(TopLevel::Infer(stmts))
            }
            Token::Import => {
                self.advance();
                let path = match self.advance() {
                    Token::String(p) => p.clone(),
                    _ => bail!("import requires a string literal: import \"file.at\""),
                };
                Ok(TopLevel::Import(path))
            }
            Token::Eof => bail!("unexpected EOF"),
            _ => bail!("expected model/train/infer, found {:?}", self.current()),
        }
    }

    fn parse_model(&mut self) -> Result<ModelDef> {
        let name = match self.advance() {
            Token::Ident(name) => name.clone(),
            t => bail!("expected model name, found {:?}", t),
        };
        self.expect(Token::Colon)?;
        self.expect(Token::Newline)?;
        self.expect(Token::Indent)?;

        let mut fields = Vec::new();
        let mut forward = Vec::new();
        let mut forward_param = None;
        let mut forward_return = None;

        while !matches!(self.current(), Token::Dedent | Token::Eof) {
            match self.current() {
                Token::Forward => {
                    let (stmts, param, ret) = self.parse_method()?;
                    forward = stmts;
                    forward_param = param;
                    forward_return = ret;
                }
                Token::Ident(_) => {
                    if self.peek_is(1, &Token::Colon) && self.peek_is(2, &Token::Tensor) {
                        fields.push(self.parse_field()?);
                    } else {
                        self.consume_newlines();
                    }
                }
                Token::Newline => {
                    self.advance();
                }
                _ => {
                    self.consume_newlines();
                }
            }
        }
        self.expect(Token::Dedent)?;
        Ok(ModelDef { name, fields, forward_param, forward_return, forward })
    }

    fn peek_is(&self, offset: usize, expected: &Token) -> bool {
        if self.pos + offset >= self.tokens.len() { return false; }
        std::mem::discriminant(&self.tokens[self.pos + offset]) == std::mem::discriminant(expected)
    }

    fn parse_field(&mut self) -> Result<Field> {
        let name = match self.advance() {
            Token::Ident(name) => name.clone(),
            t => bail!("expected field name, found {:?}", t),
        };
        self.expect(Token::Colon)?;
        let (dtype, shape) = self.parse_tensor_type()?;
        self.expect(Token::Newline)?;
        Ok(Field { name, dtype, shape })
    }

    fn parse_tensor_type(&mut self) -> Result<(DType, Shape)> {
        self.expect(Token::Tensor)?;
        self.expect(Token::LBracket)?;
        let dtype = match self.advance() {
            Token::F32 => DType::F32,
            Token::F16 => DType::F16,
            Token::I32 => DType::I32,
            t => bail!("expected dtype, found {:?}", t),
        };
        self.expect(Token::Comma)?;
        let shape = self.parse_shape()?;
        self.expect(Token::RBracket)?;
        Ok((dtype, shape))
    }

    fn parse_shape(&mut self) -> Result<Shape> {
        self.expect(Token::LParen)?;
        let mut dims = Vec::new();
        if !matches!(self.current(), Token::RParen) {
            loop {
                dims.push(self.parse_dim()?);
                if matches!(self.current(), Token::Comma) {
                    self.advance();
                    // Allow trailing comma: if next is RParen, break
                    if matches!(self.current(), Token::RParen) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(Token::RParen)?;
        Ok(Shape(dims))
    }

    fn parse_dim(&mut self) -> Result<Dim> {
        match self.advance() {
            Token::Number(n) => Ok(Dim::Fixed(*n as usize)),
            Token::Ident(s) => Ok(Dim::Symbolic(s.clone())),
            t => bail!("expected dimension, found {:?}", t),
        }
    }

    fn parse_method(&mut self) -> Result<(Vec<Stmt>, Option<(String, DType, Shape)>, Option<(DType, Shape)>)> {
        // "forward" is tokenized as Token::Forward (keyword)
        self.expect(Token::Forward)?;
        self.expect(Token::LParen)?;
        let param_name = match self.advance() {
            Token::Ident(name) => name.clone(),
            t => bail!("expected param name, found {:?}", t),
        };
        self.expect(Token::Colon)?;
        let param_type = self.parse_tensor_type()?;
        self.expect(Token::RParen)?;
        self.expect(Token::Arrow)?;
        let return_type = self.parse_tensor_type()?;
        self.expect(Token::Colon)?;
        self.expect(Token::Newline)?;
        self.expect(Token::Indent)?;
        let stmts = self.parse_block()?;
        self.expect(Token::Dedent)?;
        Ok((stmts, Some((param_name, param_type.0, param_type.1)), Some((return_type.0, return_type.1))))
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        let mut stmts = Vec::new();
        while !matches!(self.current(), Token::Dedent | Token::Eof) {
            self.consume_newlines();
            if matches!(self.current(), Token::Dedent | Token::Eof) { break; }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn consume_newlines(&mut self) {
        while matches!(self.current(), Token::Newline) {
            self.advance();
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        match self.current() {
            Token::Ident(name) if self.peek_is(1, &Token::Eq) => {
                let name = name.clone();
                self.advance();
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(Token::Newline)?;
                Ok(Stmt::Assign { name, value: expr })
            }
            Token::Return => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(Token::Newline)?;
                Ok(Stmt::Return(expr))
            }
            Token::For => {
                self.advance();
                let var = match self.advance() {
                    Token::Ident(name) => name.clone(),
                    t => bail!("expected loop variable, found {:?}", t),
                };
                self.expect(Token::In)?;
                let start = self.parse_range_start()?;
                self.expect(Token::DotDot)?;
                let end = self.parse_range_end()?;
                self.expect(Token::Colon)?;
                self.expect(Token::Newline)?;
                self.expect(Token::Indent)?;
                let body = self.parse_block()?;
                self.expect(Token::Dedent)?;
                Ok(Stmt::For { var: var.to_string(), start, end, body })
            }
            Token::If => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect(Token::Colon)?;
                self.expect(Token::Newline)?;
                self.expect(Token::Indent)?;
                let then_body = self.parse_block()?;
                self.expect(Token::Dedent)?;
                let else_body = if matches!(self.current(), Token::Else) {
                    self.advance();
                    self.expect(Token::Colon)?;
                    self.expect(Token::Newline)?;
                    self.expect(Token::Indent)?;
                    let body = self.parse_block()?;
                    self.expect(Token::Dedent)?;
                    body
                } else {
                    Vec::new()
                };
                Ok(Stmt::If { cond, then_body, else_body })
            }
            _ => {
                let expr = self.parse_expr()?;
                self.expect(Token::Newline)?;
                Ok(Stmt::Call(expr))
            }
        }
    }

    fn parse_range_start(&mut self) -> Result<usize> {
        match self.advance() {
            Token::Number(n) => Ok(*n as usize),
            t => bail!("expected range start number, found {:?}", t),
        }
    }

    fn parse_range_end(&mut self) -> Result<usize> {
        match self.advance() {
            Token::Number(n) => Ok(*n as usize),
            t => bail!("expected range end number, found {:?}", t),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_binary(0)
    }

    fn parse_binary(&mut self, min_prec: u8) -> Result<Expr> {
        let mut left = self.parse_unary()?;

        while let Some((op, prec)) = self.current_binary_op_prec() {
            if prec < min_prec { break; }
            self.advance();
            let right = self.parse_binary(prec + 1)?;
            left = Expr::BinaryOp {
                left: Box::new(left),
                op,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn current_binary_op_prec(&self) -> Option<(BinOp, u8)> {
        match self.current() {
            Token::At => Some((BinOp::MatMul, 5)),
            Token::Star | Token::Slash | Token::Modulo => {
                let op = if matches!(self.current(), Token::Star) { BinOp::Mul }
                    else if matches!(self.current(), Token::Slash) { BinOp::Div }
                    else { BinOp::Mod };
                Some((op, 4))
            }
            Token::Plus | Token::Minus => {
                let op = if matches!(self.current(), Token::Plus) { BinOp::Add } else { BinOp::Sub };
                Some((op, 3))
            }
            Token::Lt | Token::Gt | Token::Le | Token::Ge => {
                let op = match self.current() {
                    Token::Lt => BinOp::Lt,
                    Token::Gt => BinOp::Gt,
                    Token::Le => BinOp::Le,
                    Token::Ge => BinOp::Ge,
                    _ => unreachable!(),
                };
                Some((op, 2))
            }
            Token::EqEq | Token::Neq => {
                let op = if matches!(self.current(), Token::EqEq) { BinOp::Eq } else { BinOp::Ne };
                Some((op, 1))
            }
            Token::And => Some((BinOp::And, 0)),
            Token::Or => Some((BinOp::Or, 0)),
            _ => None,
        }
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.current() {
            Token::Minus => {
                self.advance();
                let expr = self.parse_unary()?;
                if let Expr::Literal(v) = expr {
                    Ok(Expr::Literal(-v))
                } else {
                    Ok(Expr::Call { name: "neg".into(), args: vec![expr] })
                }
            }
            Token::Plus => {
                self.advance();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        // Handle keyword functions (relu, softmax, cross_entropy, load_csv, save, print, opt_step)
        let keyword_name = match self.current() {
            Token::Relu => Some("relu".to_string()),
            Token::Softmax => Some("softmax".to_string()),
            Token::CrossEntropy => Some("cross_entropy".to_string()),
            Token::LoadCsv => Some("load_csv".to_string()),
            Token::Save => Some("save".to_string()),
            Token::Load => Some("load".to_string()),
            Token::Print => Some("print".to_string()),
            Token::OptStep => Some("opt_step".to_string()),
            Token::Mse => Some("mse".to_string()),
            Token::Tanh => Some("tanh".to_string()),
            Token::Dropout => Some("dropout".to_string()),
            _ => None,
        };

        if let Some(name) = keyword_name {
            self.advance();
            if matches!(self.current(), Token::LParen) {
                self.advance();
                let mut args = Vec::new();
                if !matches!(self.current(), Token::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if matches!(self.current(), Token::Comma) {
                            self.advance();
                        } else { break; }
                    }
                }
                self.expect(Token::RParen)?;
                return Ok(Expr::Call { name, args });
            } else {
                bail!("expected '(' after keyword function {}", name);
            }
        }

        match self.current() {
            Token::Number(n) => {
                let v = *n;
                self.advance();
                Ok(Expr::Literal(v))
            }
            Token::String(s) => {
                let val = s.clone();
                self.advance();
                Ok(Expr::LiteralStr(val))
            }
            Token::Ident(name) => {
                let name = name.clone();
                self.advance();
                // Handle method calls: receiver.method(...)
                if matches!(self.current(), Token::Dot) {
                    self.advance(); // consume '.'
                    let method = match self.current() {
                        Token::Forward => { self.advance(); "forward".to_string() }
                        Token::Backward => { self.advance(); "backward".to_string() }
                        Token::Ident(m) => { let n = m.clone(); self.advance(); n }
                        t => bail!("expected method name after '.', found {:?}", t),
                    };
                    self.expect(Token::LParen)?;
                    let mut args = Vec::new();
                    if !matches!(self.current(), Token::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.current(), Token::Comma) {
                                self.advance();
                            } else { break; }
                        }
                    }
                    self.expect(Token::RParen)?;
                    return Ok(Expr::Call { name: format!("{}.{}", name, method), args });
                }
                // Regular function call or variable
                if matches!(self.current(), Token::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    if !matches!(self.current(), Token::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.current(), Token::Comma) {
                                self.advance();
                            } else { break; }
                        }
                    }
                    self.expect(Token::RParen)?;
                    Ok(Expr::Call { name, args })
                } else if matches!(self.current(), Token::LBracket) {
                    self.advance();
                    let mut indices = Vec::new();
                    if !matches!(self.current(), Token::RBracket) {
                        loop {
                            indices.push(self.parse_slice()?);
                            if matches!(self.current(), Token::Comma) {
                                self.advance();
                            } else { break; }
                        }
                    }
                    self.expect(Token::RBracket)?;
                    Ok(Expr::Index { base: name, indices })
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Token::LBracket2 => {
                self.advance();
                let mut elems = Vec::new();
                if !matches!(self.current(), Token::RBracket2) {
                    loop {
                        elems.push(self.parse_expr()?);
                        if matches!(self.current(), Token::Comma) {
                            self.advance();
                        } else { break; }
                    }
                }
                self.expect(Token::RBracket2)?;
                Ok(Expr::TensorLit(elems))
            }
            Token::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(Token::RParen)?;
                Ok(expr)
            }
            t => bail!("unexpected token in expression: {:?}", t),
        }
    }

    fn parse_slice(&mut self) -> Result<Slice> {
        if matches!(self.current(), Token::Colon) {
            self.advance();
            let end = if let Token::Number(n) = self.current() {
                let v = *n as usize;
                self.advance();
                Some(v)
            } else { None };
            Ok(Slice::Range(None, end))
        } else if let Token::Number(n) = self.current() {
            let start = *n as usize;
            self.advance();
            if matches!(self.current(), Token::Colon) {
                self.advance();
                let end = if let Token::Number(n) = self.current() {
                    let v = *n as usize;
                    self.advance();
                    Some(v)
                } else { None };
                Ok(Slice::Range(Some(start), end))
            } else {
                Ok(Slice::Index(start))
            }
        } else {
            let expr = self.parse_expr()?;
            Ok(Slice::Expr(Box::new(expr)))
        }
    }
}