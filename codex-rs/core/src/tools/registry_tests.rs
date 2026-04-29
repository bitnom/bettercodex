use super::*;
use pretty_assertions::assert_eq;
use serde_json::json;

#[derive(Default)]
struct TestHandler;

impl ToolHandler for TestHandler {
    type Output = crate::tools::context::FunctionToolOutput;

    fn kind(&self) -> ToolKind {
        ToolKind::Function
    }

    async fn handle(&self, _invocation: ToolInvocation) -> Result<Self::Output, FunctionCallError> {
        Ok(crate::tools::context::FunctionToolOutput::from_text(
            "ok".to_string(),
            Some(true),
        ))
    }
}

#[test]
fn handler_looks_up_namespaced_aliases_explicitly() {
    let plain_handler = Arc::new(TestHandler) as Arc<dyn AnyToolHandler>;
    let namespaced_handler = Arc::new(TestHandler) as Arc<dyn AnyToolHandler>;
    let namespace = "mcp__codex_apps__gmail";
    let tool_name = "gmail_get_recent_emails";
    let plain_name = codex_tools::ToolName::plain(tool_name);
    let namespaced_name = codex_tools::ToolName::namespaced(namespace, tool_name);
    let registry = ToolRegistry::new(HashMap::from([
        (plain_name.clone(), Arc::clone(&plain_handler)),
        (namespaced_name.clone(), Arc::clone(&namespaced_handler)),
    ]));

    let plain = registry.handler(&plain_name);
    let namespaced = registry.handler(&namespaced_name);
    let missing_namespaced = registry.handler(&codex_tools::ToolName::namespaced(
        "mcp__codex_apps__calendar",
        tool_name,
    ));

    assert_eq!(plain.is_some(), true);
    assert_eq!(namespaced.is_some(), true);
    assert_eq!(missing_namespaced.is_none(), true);
    assert!(
        plain
            .as_ref()
            .is_some_and(|handler| Arc::ptr_eq(handler, &plain_handler))
    );
    assert!(
        namespaced
            .as_ref()
            .is_some_and(|handler| Arc::ptr_eq(handler, &namespaced_handler))
    );
}

#[test]
fn pre_tool_use_update_rewrites_shell_command_string_arguments() {
    let mut arguments = json!({
        "command": "git status",
        "workdir": "/workspace"
    })
    .to_string();

    apply_function_updated_input(&mut arguments, json!({ "command": "rtk git status" }))
        .expect("updated input should apply");

    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&arguments).expect("parse updated arguments"),
        json!({
            "command": "rtk git status",
            "workdir": "/workspace"
        })
    );
}

#[test]
fn pre_tool_use_update_rewrites_shell_command_vector_arguments() {
    let mut arguments = json!({
        "command": ["git", "status"],
        "workdir": "/workspace"
    })
    .to_string();

    apply_function_updated_input(&mut arguments, json!({ "command": "rtk git status" }))
        .expect("updated input should apply");

    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&arguments).expect("parse updated arguments"),
        json!({
            "command": ["rtk", "git", "status"],
            "workdir": "/workspace"
        })
    );
}

#[test]
fn pre_tool_use_update_rewrites_exec_command_cmd_arguments() {
    let mut arguments = json!({
        "cmd": "git status",
        "workdir": "/workspace"
    })
    .to_string();

    apply_function_updated_input(&mut arguments, json!({ "command": "rtk git status" }))
        .expect("updated input should apply");

    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&arguments).expect("parse updated arguments"),
        json!({
            "cmd": "rtk git status",
            "workdir": "/workspace"
        })
    );
}

#[test]
fn pre_tool_use_update_rewrites_apply_patch_input_arguments() {
    let mut arguments = json!({
        "input": "*** Begin Patch\n*** End Patch"
    })
    .to_string();

    apply_function_updated_input(
        &mut arguments,
        json!({ "command": "*** Begin Patch\n*** Add File: file.txt\n+ok\n*** End Patch" }),
    )
    .expect("updated input should apply");

    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&arguments).expect("parse updated arguments"),
        json!({
            "input": "*** Begin Patch\n*** Add File: file.txt\n+ok\n*** End Patch"
        })
    );
}
