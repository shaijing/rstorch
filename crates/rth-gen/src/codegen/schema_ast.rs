//! Parser for the dispatcher schema embedded in Declarations.yaml.

#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct FunctionSchema<'a> {
    pub name: &'a str,
    pub overload: &'a str,
    pub arguments: Vec<Argument<'a>>,
    pub returns: Vec<Value<'a>>,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Argument<'a> {
    pub value: Value<'a>,
    pub keyword_only: bool,
    pub default: Option<&'a str>,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Value<'a> {
    pub name: Option<&'a str>,
    pub ty: SchemaType<'a>,
    pub alias: Option<Alias<'a>>,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum SchemaType<'a> {
    Base(&'a str),
    Optional(Box<Self>),
    List { element: Box<Self>, size: Option<usize> },
}

#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Alias<'a> {
    pub before: Vec<&'a str>,
    pub after: Vec<&'a str>,
    pub writes: bool,
}

type ParseResult<T> = Result<T, &'static str>;

impl<'a> FunctionSchema<'a> {
    pub(crate) fn parse(schema: &'a str) -> ParseResult<Self> {
        // Alias annotations can also contain arrows. Only the outer arrow
        // separates the argument list from the return type.
        let parts = split_top_level(schema, "->")?;
        let [signature, returns] = parts.as_slice() else {
            return Err("expected one schema return arrow");
        };
        let (name, arguments) = signature.split_once('(').ok_or("expected argument list")?;
        let arguments = arguments.strip_suffix(')').ok_or("unclosed argument list")?;
        let (name, overload) = name.split_once('.').unwrap_or((name, ""));
        let mut keyword_only = false;
        let mut args = Vec::new();
        for argument in fields(arguments)? {
            if argument == "*" {
                if keyword_only {
                    return Err("repeated keyword-only separator");
                }
                keyword_only = true;
                continue;
            }
            let (value, default) = match argument.split_once('=') {
                Some((value, default)) if !default.trim().is_empty() => {
                    (value.trim(), Some(default.trim()))
                }
                Some(_) => return Err("empty argument default"),
                None => (argument, None),
            };
            let value = Value::parse(value)?;
            if value.name.is_none() {
                return Err("missing argument name");
            }
            if args.iter().any(|previous: &Argument<'_>| previous.value.name == value.name) {
                return Err("duplicate argument name");
            }
            args.push(Argument { value, keyword_only, default });
        }
        let returns = if let Some(tuple) = returns.strip_prefix('(') {
            fields(tuple.strip_suffix(')').ok_or("unclosed return tuple")?)?
        } else {
            vec![*returns]
        };
        let returns = returns.into_iter().map(Value::parse).collect::<ParseResult<_>>()?;
        Ok(Self { name, overload, arguments: args, returns })
    }
}

impl<'a> Value<'a> {
    fn parse(value: &'a str) -> ParseResult<Self> {
        let mut parts = split_top_level(value, " ")?;
        parts.retain(|part| !part.is_empty());
        let (ty, name) = match parts.as_slice() {
            [ty] => (*ty, None),
            [ty, name] if identifier(name) => (*ty, Some(*name)),
            _ => return Err("expected type and optional name"),
        };
        let (ty, alias) = parse_type(ty)?;
        Ok(Self { name, ty, alias })
    }
}

fn identifier(value: &str) -> bool {
    let mut chars = value.bytes();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn parse_type(ty: &str) -> ParseResult<(SchemaType<'_>, Option<Alias<'_>>)> {
    if let Some(inner) = ty.strip_suffix('?') {
        let (inner, alias) = parse_type(inner)?;
        return Ok((SchemaType::Optional(Box::new(inner)), alias));
    }
    if let Some(list) = ty.strip_suffix(']') {
        let (inner, size) = list.rsplit_once('[').ok_or("missing list size delimiter")?;
        let size = if size.is_empty() {
            None
        } else {
            Some(size.parse().map_err(|_| "invalid list size")?)
        };
        let (element, alias) = parse_type(inner)?;
        return Ok((SchemaType::List { element: Box::new(element), size }, alias));
    }
    let (base, alias) = if let Some((base, annotation)) = ty.split_once('(') {
        let annotation = annotation.strip_suffix(')').ok_or("unclosed alias annotation")?;
        (base, Some(Alias::parse(annotation)?))
    } else {
        (ty, None)
    };
    if !identifier(base) {
        return Err("invalid base type");
    }
    Ok((SchemaType::Base(base), alias))
}

impl<'a> Alias<'a> {
    pub(crate) fn post_call_labels(&self) -> &[&'a str] {
        if self.after.is_empty() { &self.before } else { &self.after }
    }

    pub(crate) fn parse(annotation: &'a str) -> ParseResult<Self> {
        let (before, after) = annotation.split_once("->").unwrap_or((annotation, ""));
        let before = before.trim();
        let writes = before.ends_with('!');
        let before: Vec<_> = before.trim_suffix('!').split('|').collect();
        let after = after.trim();
        let after: Vec<_> = if after.is_empty() { vec![] } else { after.split('|').collect() };
        let valid_set = |set: &[&str]| {
            set.iter().all(|item| item.len() == 1 && item.as_bytes()[0].is_ascii_lowercase())
        };
        if !valid_set(&before)
            || (!valid_set(&after) && after != ["*"])
            || (writes && before.len() != 1)
            || (annotation.contains("->") && after.is_empty())
        {
            return Err("invalid alias annotation");
        }
        Ok(Self { before, after, writes })
    }
}

fn fields(value: &str) -> ParseResult<Vec<&str>> {
    if value.trim().is_empty() {
        return Ok(vec![]);
    }
    let fields = split_top_level(value, ",")?;
    if fields.contains(&"") {
        return Err("empty field");
    }
    Ok(fields)
}

fn split_top_level<'a>(value: &'a str, separator: &str) -> ParseResult<Vec<&'a str>> {
    let mut parts = Vec::new();
    let mut end_delimiters = Vec::new();
    let mut quote = None;
    let mut escaped = false;
    let mut start = 0;
    for (index, ch) in value.char_indices() {
        if index < start {
            continue;
        }
        if let Some(delimiter) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == delimiter {
                quote = None;
            }
        } else if end_delimiters.is_empty() && value[index..].starts_with(separator) {
            parts.push(value[start..index].trim());
            start = index + separator.len();
        } else {
            match ch {
                '\'' | '"' => quote = Some(ch),
                '(' => end_delimiters.push(')'),
                '[' => end_delimiters.push(']'),
                '{' => end_delimiters.push('}'),
                ')' | ']' | '}' if end_delimiters.pop() != Some(ch) => {
                    return Err("unbalanced schema delimiters");
                }
                _ => {}
            }
        }
    }
    if quote.is_some() || !end_delimiters.is_empty() {
        return Err("unclosed quoted value or delimiter");
    }
    parts.push(value[start..].trim());
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::{Alias, FunctionSchema, SchemaType};

    #[test]
    fn parses_nested_types_defaults_and_alias_transitions() {
        let schema = FunctionSchema::parse(
            r#"aten::example.out(Tensor(a -> *) self, Tensor?[] items, *, int[2]? dims=[1, 2], str mode="x,y -> z", Tensor(b!) out) -> (Tensor(b!) output, int count)"#,
        )
        .unwrap();
        assert_eq!((schema.name, schema.overload), ("aten::example", "out"));
        assert_eq!(
            schema.arguments[0].value.alias,
            Some(Alias { before: vec!["a"], after: vec!["*"], writes: false })
        );
        assert_eq!(
            schema.arguments[1].value.ty,
            SchemaType::List {
                element: Box::new(SchemaType::Optional(Box::new(SchemaType::Base("Tensor")))),
                size: None,
            }
        );
        assert_eq!(
            schema.arguments[2].value.ty,
            SchemaType::Optional(Box::new(SchemaType::List {
                element: Box::new(SchemaType::Base("int")),
                size: Some(2),
            }))
        );
        assert!(schema.arguments[2].keyword_only);
        assert_eq!(schema.arguments[2].default, Some("[1, 2]"));
        assert_eq!(schema.arguments[3].default, Some(r#""x,y -> z""#));
        assert_eq!(schema.returns[0].name, Some("output"));
        assert_eq!(schema.returns[0].alias, schema.arguments[4].value.alias);
        assert!(schema.returns[0].alias.as_ref().unwrap().writes);
    }

    #[test]
    fn rejects_malformed_schema() {
        for schema in [
            "aten::example(int[2 x) -> Tensor",
            "aten::example(int x=) -> Tensor",
            "aten::example(int x, int x) -> Tensor",
            "aten::example(Tensor(a|b!) self) -> Tensor",
        ] {
            assert!(FunctionSchema::parse(schema).is_err(), "{schema}");
        }
    }
}
