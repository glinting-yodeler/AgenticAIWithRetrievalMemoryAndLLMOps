#!/usr/bin/env python3
"""Quickstart setup script for Agent-PA-3.

Steps:
  1. Check prerequisites — uv, Databricks CLI.
  2. Set up .env — copy .env.example → .env (or create a minimal one).
  3. Databricks auth — use --profile if provided, otherwise list existing profiles
     for interactive selection, or create a new DEFAULT profile with --host / prompt.
  4. MLflow experiment — create or reuse an experiment. Update .env.
  5. Lakebase setup (autoscaling only) — set up via CLI args or interactive selection.
  6. Print summary.

Usage:
    uv run quickstart [OPTIONS]
"""

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path


def print_header(text: str) -> None:
    print(f"\n{'=' * 67}")
    print(text)
    print("=" * 67)


def print_step(text: str) -> None:
    print(f"\n{text}")


def print_success(text: str) -> None:
    print(f"[SUCCESS] {text}")


def print_error(text: str) -> None:
    print(f"✗ {text}", file=sys.stderr)


def command_exists(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def run_command(cmd: list[str], capture_output: bool = True, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=capture_output, text=True, check=check)


def check_prerequisites() -> dict[str, bool]:
    print_step("Checking prerequisites...")
    prereqs = {
        "uv": command_exists("uv"),
        "databricks": command_exists("databricks"),
    }
    for name, installed in prereqs.items():
        if installed:
            try:
                version = run_command([name, "--version"]).stdout.strip()
                print_success(f"{name} is installed: {version}")
            except Exception:
                print_success(f"{name} is installed")
        else:
            print(f"  {name} is not installed")
    return prereqs


def check_missing_prerequisites(prereqs: dict[str, bool]) -> list[str]:
    missing = []
    if not prereqs["uv"]:
        missing.append("uv - Install with: curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not prereqs["databricks"]:
        missing.append(
            "Databricks CLI - Install with: curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh"
        )
    if missing:
        missing.append(
            "Note: These install commands are for Unix/macOS. For Windows, please visit the official documentation."
        )
    return missing


def setup_env_file() -> None:
    print_step("Setting up configuration files...")
    env_local = Path(".env")
    env_example = Path(".env.example")
    if env_local.exists():
        print("  .env already exists, skipping copy...")
    elif env_example.exists():
        shutil.copy(env_example, env_local)
        print_success("Copied .env.example to .env")
    else:
        env_local.write_text(
            "# Databricks configuration\n"
            "DATABRICKS_CONFIG_PROFILE=DEFAULT\n"
            "LLM_ENDPOINT_NAME=databricks-meta-llama-3-3-70b-instruct\n"
        )
        print_success("Created .env")


def update_env_file(key: str, value: str) -> None:
    env_file = Path(".env")
    if not env_file.exists():
        env_file.write_text(f"{key}={value}\n")
        return
    content = env_file.read_text()
    pattern = rf"^{re.escape(key)}=.*$"
    if re.search(pattern, content, re.MULTILINE):
        content = re.sub(pattern, f"{key}={value}", content, flags=re.MULTILINE)
    else:
        if not content.endswith("\n"):
            content += "\n"
        content += f"{key}={value}\n"
    env_file.write_text(content)


def get_env_value(key: str) -> str:
    env_file = Path(".env")
    if not env_file.exists():
        return ""
    content = env_file.read_text()
    pattern = rf"^{re.escape(key)}=(.*)$"
    match = re.search(pattern, content, re.MULTILINE)
    if match:
        return match.group(1).strip().strip('"').strip("'")
    return ""


def get_databricks_profiles() -> list[dict]:
    try:
        result = run_command(["databricks", "auth", "profiles"], check=False)
        if result.returncode != 0 or not result.stdout.strip():
            return []
        lines = result.stdout.strip().split("\n")
        if len(lines) <= 1:
            return []
        profiles = []
        for line in lines[1:]:
            if line.strip():
                parts = line.split()
                if parts:
                    profiles.append({"name": parts[0], "line": line})
        return profiles
    except Exception:
        return []


def validate_profile(profile_name: str) -> bool:
    try:
        env = {"DATABRICKS_CONFIG_PROFILE": profile_name}
        result = subprocess.run(
            ["databricks", "current-user", "me"],
            check=False,
            env={**os.environ, **env},
        )
        return result.returncode == 0
    except Exception:
        return False


def authenticate_profile(profile_name: str, host: str = None) -> bool:
    print(f"\nAuthenticating profile '{profile_name}'...")
    print("You will be prompted to log in to Databricks in your browser.\n")
    cmd = ["databricks", "auth", "login", "--profile", profile_name]
    if host:
        cmd.extend(["--host", host])
    try:
        result = subprocess.run(cmd)
        return result.returncode == 0
    except Exception as e:
        print_error(f"Authentication failed: {e}")
        return False


def select_profile_interactive(profiles: list[dict]) -> str:
    print("\nFound existing Databricks profiles:\n")
    for i, profile in enumerate(profiles, 1):
        print(f"  {i}) {profile['line']}")
    print()
    while True:
        choice = input("Enter the number of the profile you want to use: ").strip()
        if not choice:
            print_error("Profile selection is required")
            continue
        try:
            index = int(choice) - 1
            if 0 <= index < len(profiles):
                return profiles[index]["name"]
            else:
                print_error(f"Please choose a number between 1 and {len(profiles)}")
        except ValueError:
            print_error("Please enter a valid number")


def setup_databricks_auth(profile_arg: str = None, host_arg: str = None) -> str:
    print_step("Setting up Databricks authentication...")
    if profile_arg:
        profile_name = profile_arg
        print(f"Using specified profile: {profile_name}")
    else:
        profiles = get_databricks_profiles()
        if profiles:
            profile_name = select_profile_interactive(profiles)
            print(f"\nSelected profile: {profile_name}")
        else:
            profile_name = None

    if profile_name:
        if validate_profile(profile_name):
            print_success(f"Successfully validated profile '{profile_name}'")
        else:
            print(f"Profile '{profile_name}' is not authenticated.")
            if not authenticate_profile(profile_name):
                print_error(f"Failed to authenticate profile '{profile_name}'")
                sys.exit(1)
            print_success(f"Successfully authenticated profile '{profile_name}'")
    else:
        print("No existing profiles found. Setting up Databricks authentication...")
        if host_arg:
            host = host_arg
        else:
            host = input(
                "\nPlease enter your Databricks host URL\n(e.g., https://your-workspace.cloud.databricks.com): "
            ).strip()
            if not host:
                print_error("Databricks host is required")
                sys.exit(1)
        profile_name = "DEFAULT"
        if not authenticate_profile(profile_name, host):
            print_error("Databricks authentication failed")
            sys.exit(1)
        print_success("Successfully authenticated with Databricks")

    update_env_file("DATABRICKS_CONFIG_PROFILE", profile_name)
    print_success(f"Databricks profile '{profile_name}' saved to .env")
    return profile_name


def get_workspace_client(profile_name: str):
    try:
        from databricks.sdk import WorkspaceClient
        return WorkspaceClient(profile=profile_name)
    except Exception:
        return None


def get_databricks_username(profile_name: str) -> str:
    try:
        w = get_workspace_client(profile_name)
        if w:
            return w.current_user.me().user_name or ""
        raise RuntimeError("Could not connect to Databricks workspace")
    except Exception as e:
        print_error(f"Failed to get Databricks username: {e}")
        sys.exit(1)


def create_mlflow_experiment(profile_name: str, username: str) -> tuple[str, str]:
    print_step("Setting up MLflow experiment...")
    w = get_workspace_client(profile_name)
    if not w:
        print_error("Could not connect to Databricks workspace")
        sys.exit(1)

    existing_id = get_env_value("MLFLOW_EXPERIMENT_ID")
    if existing_id:
        try:
            exp = w.experiments.get_experiment(experiment_id=existing_id).experiment
            if exp and exp.name:
                print_success(f"Reusing existing experiment '{exp.name}' (ID: {existing_id})")
                return exp.name, existing_id
        except Exception:
            pass

    experiment_name = f"/Users/{username}/agent-pa-3"
    try:
        try:
            experiment_id = w.experiments.create_experiment(name=experiment_name).experiment_id or ""
            print_success(f"Created experiment '{experiment_name}' with ID: {experiment_id}")
            return experiment_name, experiment_id
        except Exception:
            pass
        print("Experiment name already exists, creating with random suffix...")
        random_suffix = secrets.token_hex(4)
        experiment_name = f"/Users/{username}/agent-pa-3-{random_suffix}"
        experiment_id = w.experiments.create_experiment(name=experiment_name).experiment_id or ""
        print_success(f"Created experiment '{experiment_name}' with ID: {experiment_id}")
        return experiment_name, experiment_id
    except Exception as e:
        print_error(f"Failed to create MLflow experiment: {e}")
        sys.exit(1)


def validate_lakebase_autoscaling_endpoint(profile_name: str, endpoint: str) -> dict | None:
    print(f"Validating Lakebase autoscaling endpoint '{endpoint}'...")
    if endpoint.startswith("projects/"):
        api_path = f"/api/2.0/postgres/{endpoint}"
    else:
        api_path = f"/api/2.0/postgres/endpoints/{endpoint}"
    result = subprocess.run(
        ["databricks", "-p", profile_name, "api", "get", api_path, "--output", "json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print_error(f"Failed to validate Lakebase endpoint: {result.stderr.strip()}")
        return None
    print_success(f"Lakebase autoscaling endpoint '{endpoint}' validated")
    try:
        data = json.loads(result.stdout)
        host = data.get("status", {}).get("hosts", {}).get("host", "")
        branch = data.get("parent", "")
    except (json.JSONDecodeError, KeyError):
        return None
    if not branch:
        return None
    return {"endpoint": endpoint, "host": host, "branch": branch}


def create_lakebase_instance(profile_name: str, name: str) -> dict | None:
    w = get_workspace_client(profile_name)
    if not w:
        print_error("Could not connect to Databricks")
        sys.exit(1)
    print(f"\nCreating Lakebase autoscaling project '{name}'...")

    project_short = name
    branch_name = f"{name}-branch"

    try:
        from databricks.sdk.service.postgres import Branch, BranchSpec, Project, ProjectSpec

        project_op = w.postgres.create_project(
            project=Project(spec=ProjectSpec(display_name=name)),
            project_id=name,
        )
        project = project_op.wait()
        project_short = project.name.removeprefix("projects/")
        print_success(f"Created project: {project_short}")
    except Exception as e:
        if "already exists" in str(e).lower() or "slug" in str(e).lower():
            print(f"  Project '{name}' already exists, using existing project.")
        else:
            print_error(f"Failed to create Lakebase instance: {e}")
            sys.exit(1)

    try:
        branch_op = w.postgres.create_branch(
            parent=f"projects/{project_short}",
            branch=Branch(spec=BranchSpec(no_expiry=True)),
            branch_id=branch_name,
        )
        branch = branch_op.wait()
        branch_name = (
            branch.name.split("/branches/")[-1] if "/branches/" in branch.name else branch_name
        )
        print_success(f"Created branch: {branch_name}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"  Branch '{branch_name}' already exists, using existing branch.")
        else:
            print_error(f"Failed to create branch: {e}")
            sys.exit(1)

    endpoint_info = validate_lakebase_autoscaling_endpoint(
        profile_name, f"projects/{project_short}/branches/{branch_name}/endpoints/primary"
    )
    if not endpoint_info:
        sys.exit(1)
    return endpoint_info


def setup_lakebase(
    profile_name: str,
    autoscaling_endpoint: str = None,
    create_new_lakebase_proj: str = None,
) -> dict:
    print_step("Setting up Lakebase (autoscaling) for agent memory...")

    if create_new_lakebase_proj:
        result = create_lakebase_instance(profile_name, create_new_lakebase_proj)
        endpoint = result["endpoint"]
        update_env_file("LAKEBASE_AUTOSCALING_ENDPOINT", endpoint)
        if result.get("host"):
            update_env_file("PGHOST", result["host"])
        print_success(f"Lakebase autoscaling endpoint saved to .env: {endpoint}")
        return result

    if autoscaling_endpoint:
        endpoint_info = validate_lakebase_autoscaling_endpoint(profile_name, autoscaling_endpoint)
        if not endpoint_info:
            sys.exit(1)
        update_env_file("LAKEBASE_AUTOSCALING_ENDPOINT", autoscaling_endpoint)
        if endpoint_info.get("host"):
            update_env_file("PGHOST", endpoint_info["host"])
        print_success(f"Lakebase autoscaling endpoint saved to .env: {autoscaling_endpoint}")
        return endpoint_info

    print("\nLakebase Setup")
    print("  1) Create a new Lakebase autoscaling instance")
    print("  2) Use an existing Lakebase autoscaling endpoint")
    print("  3) Skip (configure later)")
    print()
    while True:
        choice = input("Enter your choice (1, 2, or 3): ").strip()
        if choice in ("1", "2", "3"):
            break
        print_error("Please enter 1, 2, or 3")

    if choice == "3":
        print("  Skipping Lakebase setup. Configure LAKEBASE_AUTOSCALING_PROJECT and BRANCH in .env later.")
        return {}

    if choice == "1":
        name = input("Enter a name for the new Lakebase autoscaling project: ").strip()
        if not name:
            print_error("Project name is required")
            sys.exit(1)
        result = create_lakebase_instance(profile_name, name)
        endpoint = result["endpoint"]
        update_env_file("LAKEBASE_AUTOSCALING_ENDPOINT", endpoint)
        if result.get("host"):
            update_env_file("PGHOST", result["host"])
        print_success(f"Lakebase autoscaling endpoint saved to .env: {endpoint}")
        return result

    endpoint = input("\nEnter the autoscaling Lakebase endpoint name: ").strip()
    if not endpoint:
        print_error("Endpoint name is required")
        sys.exit(1)
    endpoint_info = validate_lakebase_autoscaling_endpoint(profile_name, endpoint)
    if not endpoint_info:
        sys.exit(1)
    update_env_file("LAKEBASE_AUTOSCALING_ENDPOINT", endpoint)
    if endpoint_info.get("host"):
        update_env_file("PGHOST", endpoint_info["host"])
    print_success(f"Lakebase autoscaling endpoint saved to .env: {endpoint}")
    return endpoint_info


def main():
    parser = argparse.ArgumentParser(
        description="Quickstart setup for Agent-PA-3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    uv run quickstart                              # Interactive setup
    uv run quickstart --profile DEFAULT            # Use existing profile
    uv run quickstart --host https://...            # Set up new profile
    uv run quickstart --lakebase-autoscaling-endpoint <endpoint>
    uv run quickstart --lakebase-create-new <project>
        """,
    )
    parser.add_argument("--profile", help="Use specified Databricks profile", metavar="NAME")
    parser.add_argument("--host", help="Databricks workspace URL", metavar="URL")
    parser.add_argument(
        "--lakebase-autoscaling-endpoint",
        help="Autoscaling Lakebase endpoint name",
        metavar="NAME",
    )
    parser.add_argument(
        "--lakebase-create-new",
        help="Create a new Lakebase autoscaling project",
        metavar="NAME",
    )

    args = parser.parse_args()

    try:
        print_header("Agent-PA-3 - Quickstart Setup")

        # Step 1: Check prerequisites
        prereqs = check_prerequisites()
        missing = check_missing_prerequisites(prereqs)
        if missing:
            print_step("Missing prerequisites:")
            for item in missing:
                print(f"  • {item}")
            sys.exit(1)

        # Step 2: Set up .env
        setup_env_file()

        # Step 3: Databricks authentication
        profile_name = setup_databricks_auth(args.profile, args.host)

        # Step 4: MLflow experiment
        print_step("Getting Databricks username...")
        username = get_databricks_username(profile_name)
        print(f"Username: {username}")

        experiment_name, experiment_id = create_mlflow_experiment(profile_name, username)
        update_env_file("MLFLOW_EXPERIMENT_ID", experiment_id)
        update_env_file("MLFLOW_TRACKING_URI", "databricks")

        # Step 5: Lakebase (autoscaling only)
        lakebase_config = setup_lakebase(
            profile_name,
            autoscaling_endpoint=args.lakebase_autoscaling_endpoint,
            create_new_lakebase_proj=args.lakebase_create_new,
        )

        # Step 6: Summary
        print_header("Setup Complete!")
        summary = f"""s
[SUCCESS] Prerequisites verified (uv, Databricks CLI)
[SUCCESS] Databricks authenticated with profile: {profile_name}
[SUCCESS] Configuration files created (.env)

[SUCCESS] MLflow experiment: {experiment_name}
  Experiment ID: {experiment_id}"""

        if lakebase_config and "endpoint" in lakebase_config:
            summary += f"\n\n[SUCCESS] Lakebase autoscaling endpoint: {lakebase_config['endpoint']}"

        summary += "\n\nNext step: Run 'uv run start-app' to start the Streamlit chat UI\n"
        print(summary)

    except KeyboardInterrupt:
        print("\n\nSetup cancelled.")
        sys.exit(1)


if __name__ == "__main__":
    main()
