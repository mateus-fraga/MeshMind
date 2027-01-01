#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Instala o MeshMind em um projeto: skills, rule, subagentes, hooks e servidor MCP.

Serve a Claude Code, OpenCode e Antigravity (agy). Inspirado na arquitetura de instalação de
SawCunha/game-production-skills (clean-room).

Uso:
  ./scripts/install_skills.sh [PASTA] --para claude,opencode,agy
  ./scripts/install_skills.sh [PASTA] --simular     # mostra o que faria
  ./scripts/install_skills.sh [PASTA] --conferir    # sai com 1 se algo faltar ou mudar
  ./scripts/install_skills.sh [PASTA] --remover     # desfaz a instalação

Regra de ouro: o que é do usuário não é apagado nem trocado. Arquivo nosso que ele editou vai para
.meshmind-skills/previous/ antes de sair; arquivo dele com o mesmo nome fica onde está.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / ".agents"
SRC_SKILLS = SRC / "skills"
SRC_RULES = SRC / "rules"
SRC_AGENTS = SRC / "agents"
SRC_HOOKS = SRC / "hooks"
SETUP_ENV = ROOT / "scripts" / "setup_env.sh"

# As outras rules são de quem desenvolve o MeshMind e ficam só neste repositório.
PROJECT_RULES = ("3d-assets.md", "characters.md")

STATE_DIR_NAME = ".meshmind-skills"
INSTALL_JSON = "install.json"
PREVIOUS_DIR = "previous"
STATE_SCHEMA = 2

BEGIN_MARK = "<!-- meshmind-skills:inicio -->"
END_MARK = "<!-- meshmind-skills:fim -->"
MCP_NAME = "meshmind"
REPO_URL = "https://github.com/mateus-fraga/MeshMind"

AGY_PLUGIN_DIR = ".agents/plugins/meshmind"
AGY_PLUGIN_MANIFEST = f"{AGY_PLUGIN_DIR}/plugin.json"
AGY_MCP_CONFIG = f"{AGY_PLUGIN_DIR}/mcp_config.json"

AGENTS: dict[str, dict[str, str]] = {
    "claude": {
        "label": "Claude Code",
        "skills": ".claude/skills",
        "rules": ".claude/rules",
        "agents": ".claude/agents",
        "hooks": ".claude/hooks",
        "doc": "CLAUDE.md",
        "mcp": ".mcp.json",
    },
    "opencode": {
        "label": "OpenCode",
        "skills": ".agents/skills",
        "agents": ".opencode/agents",
        "doc": "AGENTS.md",
        "mcp": "opencode.json",
    },
    "agy": {
        "label": "Antigravity (agy)",
        "skills": ".agents/skills",
        "rules": ".agents/rules",
        "agents": ".agents/agents",
        "doc": "AGENTS.md",
        "mcp": AGY_MCP_CONFIG,
    },
}
CLAUDE_SETTINGS = ".claude/settings.json"
HOOK_FILE = "meshmind_hooks.py"

# Únicas pastas em que o instalador põe ou tira coisas. A 0.2.0 também usava .opencode/rules.
OWNED_DIRS = {a[k] for a in AGENTS.values() for k in ("skills", "rules", "agents", "hooks") if k in a}
OWNED_DIRS.update({".opencode/rules", AGY_PLUGIN_DIR})

_VERSION_FILE = ROOT / "VERSION"
VERSION = _VERSION_FILE.read_text(encoding="utf-8").strip() if _VERSION_FILE.is_file() else "0.0.0"


class InstallError(Exception):
    """Motivo para parar antes de mudar qualquer arquivo."""


# ---------------------------------------------------------------- arquivos


def parse_agents(text: str) -> list[str]:
    names = list(AGENTS) if text.strip() == "todos" else [x.strip().lower() for x in text.split(",") if x.strip()]
    unknown = set(names) - set(AGENTS)
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f"Use {', '.join(AGENTS)} ou todos (separados por vírgula). Inválido: {sorted(unknown)}"
        )
    return [k for k in AGENTS if k in names]


def detect_agents(target: pathlib.Path) -> list[str]:
    hints = {
        "claude": (".claude", "CLAUDE.md"),
        "opencode": (".opencode", "opencode.json", "opencode.jsonc"),
        "agy": (".agents", "GEMINI.md"),
    }
    found = [k for k in AGENTS if shutil.which(k) or any((target / h).exists() for h in hints[k])]
    return found or ["agy"]


def dir_digest(path: pathlib.Path) -> str:
    """Hash do conteúdo. Ignora o cache do Python, que aparece só de rodar um script da skill."""
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.read_bytes())
        return h.hexdigest()
    for item in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(str(item.relative_to(path)).encode())
        h.update(item.read_bytes())
    return h.hexdigest()


def text_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_text(path: pathlib.Path) -> tuple[str, str]:
    """(texto com \\n, fim de linha do arquivo). Erro claro se não for UTF-8."""
    try:
        raw = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InstallError(f"{path} não está em UTF-8. Converta o arquivo e rode de novo.") from exc
    return raw.replace("\r\n", "\n"), "\r\n" if "\r\n" in raw else "\n"


def write_text(path: pathlib.Path, text: str, newline: str = "\n") -> None:
    """Grava inteiro ou não grava: uma queda no meio não deixa o arquivo do usuário pela metade."""
    path.parent.mkdir(parents=True, exist_ok=True)
    real = path.resolve()
    tmp = real.with_name(real.name + ".meshmind-tmp")
    tmp.write_bytes(text.replace("\n", newline).encode("utf-8"))
    if real.exists():
        shutil.copymode(real, tmp)
    os.replace(tmp, real)


def read_json(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    text, _ = read_text(path)
    try:
        data = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        raise InstallError(f"{path} não é um JSON válido ({exc}). Corrija e rode de novo.") from exc
    if not isinstance(data, dict):
        raise InstallError(f"{path} deveria ser um objeto JSON.")
    return data


def write_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    """Mantém o recuo e o fim de linha que o arquivo já usa."""
    text, newline = read_text(path) if path.is_file() else ("", "\n")
    first = re.search(r'\n([ \t]+)"', text)
    write_text(path, json.dumps(data, indent=first[1] if first else 2, ensure_ascii=False) + "\n", newline)


# ---------------------------------------------------------------- origem


def parse_frontmatter(path: pathlib.Path, required: tuple[str, ...]) -> tuple[dict[str, str], str]:
    """Cabeçalho simples (chave: valor, uma linha por chave) e o corpo."""
    text, _ = read_text(path)
    parts = text.split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise InstallError(f"Frontmatter YAML ausente em {path}")
    header = dict(line.split(": ", 1) for line in parts[1].splitlines() if ": " in line)
    header = {key: value.strip().strip('"') for key, value in header.items()}
    for key in required:
        if not header.get(key, "").strip():
            raise InstallError(f"Chave obrigatória '{key}:' ausente no frontmatter de {path}")
    return header, parts[2]


def list_source_rules() -> list[pathlib.Path]:
    return [SRC_RULES / name for name in PROJECT_RULES if (SRC_RULES / name).is_file()]


def list_source_agents() -> list[pathlib.Path]:
    return sorted(SRC_AGENTS.glob("*.md")) if SRC_AGENTS.is_dir() else []


def list_source_skills() -> list[pathlib.Path]:
    if not SRC_SKILLS.is_dir():
        return []
    return sorted(p for p in SRC_SKILLS.iterdir() if p.is_dir() and (p / "SKILL.md").is_file())


def render_rule(path: pathlib.Path, agent: str) -> str:
    """O Claude Code só lê `paths`; o Antigravity usa `trigger` e `globs`."""
    header, body = parse_frontmatter(path, ("description", "globs"))
    globs = [g.strip() for g in header["globs"].split(",")]
    if agent == "claude":
        lines = ["paths:", *(f'  - "{g}"' for g in globs)]
    else:
        lines = ["trigger: glob", f"globs: \"{', '.join(globs)}\"", f"description: {header['description']}"]
    return "---\n" + "\n".join(lines) + "\n---\n" + body


def render_agent(path: pathlib.Path, agent: str) -> str:
    """A origem está no formato do Claude Code; as outras ferramentas têm cabeçalho próprio."""
    header, body = parse_frontmatter(path, ("name", "description", "model"))
    if agent == "claude":
        return read_text(path)[0]
    allowed, denied = (
        [t.strip() for t in header.get(key, default).split(",")] for key, default in (("tools", "Edit"), ("disallowedTools", ""))
    )
    read_only = "Edit" not in allowed or "Edit" in denied
    lines = [f"name: {header['name']}", f"description: {header['description']}"]
    if agent == "opencode":
        lines += ["mode: subagent", "permission:", "  task: deny"]
        if read_only:
            lines.append("  edit: deny")
    else:
        lines += [f"model: {'flash' if header['model'] == 'haiku' else 'pro'}", "subagent: true", "mainAgent: false"]
    return "---\n" + "\n".join(lines) + "\n---\n" + body


def is_clone() -> bool:
    return (ROOT / ".git").exists()


def mcp_command() -> list[str]:
    """Servidor MCP pelo uvx: não precisa de clone nem de .venv no projeto do usuário."""
    source = ROOT.as_posix() if is_clone() else f"git+{REPO_URL}@v{VERSION}"
    return ["uvx", "--python", ">=3.11", "--from", f"meshmind[qa] @ {source}" if "+" in source else f"{source}[qa]", "meshmind", "serve"]


def mcp_entry(agent: str) -> dict[str, Any]:
    command = mcp_command()
    if agent == "opencode":
        return {"type": "local", "command": command, "enabled": True}
    return {"command": command[0], "args": command[1:]}


def hooks_config() -> dict[str, list[dict[str, Any]]]:
    def run(event: str) -> list[dict[str, Any]]:
        script = f"${{CLAUDE_PROJECT_DIR}}/.claude/hooks/{HOOK_FILE}"
        args = ["run", "--quiet", "--no-project", "--script", script, event]
        return [{"type": "command", "command": "uv", "args": args, "timeout": 15}]

    return {
        "PreToolUse": [{"matcher": "Bash|PowerShell|Write|Edit|mcp__meshmind__.*", "hooks": run("guard")}],
        "PostToolUse": [{"matcher": "mcp__meshmind__.*", "hooks": run("track")}],
        "Stop": [{"hooks": run("finish")}],
    }


def build_instruction_block(skills: list[pathlib.Path]) -> str:
    names = ", ".join(f"`{s.name}`" for s in skills)
    return (
        f"{BEGIN_MARK}\n"
        "## MeshMind\n\n"
        f"Skills de assets 3D: {names}.\n"
        "Carregue a skill correspondente antes de criar, consertar, validar ou exportar um asset 3D no Blender, "
        "ou de levá-lo para a Unity.\n"
        f"{END_MARK}\n"
    )


# ---------------------------------------------------------------- instalação


class Installer:
    def __init__(self, target: pathlib.Path, *, dry_run: bool, force: bool = False) -> None:
        self.target = target
        self.dry = dry_run
        self.force = force
        self.state_dir = target / STATE_DIR_NAME
        self.state_file = self.state_dir / INSTALL_JSON
        self.broken_state = False
        try:
            self.state = read_json(self.state_file)
        except InstallError as exc:
            # Sem a ficha, tudo que já existe é tratado como do usuário: nada se perde.
            print(f"    [AVISO] {exc} Seguindo sem ela.")
            self.state = {}
            self.broken_state = True
        # A 0.2.0 gravava os caminhos com "\\" no Windows.
        hashes = self.state.get("hashes")
        hashes = hashes if isinstance(hashes, dict) else {}
        self.old_hashes = {str(k).replace("\\", "/"): str(v) for k, v in hashes.items()}
        paths = self.state.get("installed_paths")
        self.old_paths = [str(p).replace("\\", "/") for p in paths] if isinstance(paths, list) else []
        self.hashes: dict[str, str] = {}
        self.docs: list[str] = []
        self.mcp_files: list[str] = []
        self.has_hooks = False

    def inside(self, rel: str) -> pathlib.Path | None:
        """Caminho de um item nosso, ou None se ele sai das pastas conhecidas ou do projeto.

        A ficha pode vir de um repositório de terceiros: ela não escolhe o que será apagado.
        """
        pure = pathlib.PurePosixPath(rel.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts or pure.parent.as_posix() not in OWNED_DIRS:
            return None
        path = self.target / pure
        if not path.parent.resolve().is_relative_to(self.target):
            return None
        return path

    def set_aside(self, path: pathlib.Path) -> None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = self.state_dir / PREVIOUS_DIR / f"{path.name}.{stamp}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(backup))

    def put(self, rel: str, source: pathlib.Path | bytes, digest: str) -> None:
        """Instala uma pasta ou o conteúdo de um arquivo, sem passar por cima do que é do usuário."""
        path = self.inside(rel)
        if path is None:
            print(f"    [MANTIDO] {rel}: a pasta aponta para fora do projeto")
            return
        if isinstance(source, pathlib.Path) and path.resolve() == source.resolve():
            return
        if path.is_symlink():
            print(f"    [MANTIDO] {rel}: é um link seu")
            return
        if path.exists():
            current = dir_digest(path)
            if current == digest:
                self.hashes[rel] = digest
                print(f"    [OK] {rel}")
                return
            ours = self.old_hashes.get(rel)
            if ours is None and not self.force:
                print(f"    [MANTIDO] {rel}: já existia e não é do MeshMind (--forcar guarda uma cópia e troca)")
                return
            edited = current != ours
            if edited:
                print(f"    [BACKUP] {rel} -> {STATE_DIR_NAME}/{PREVIOUS_DIR}/")
            if not self.dry:
                if edited:
                    self.set_aside(path)
                elif path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        if not self.dry:
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(source, pathlib.Path):
                shutil.copytree(source, path, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                path.write_bytes(source)
        self.hashes[rel] = digest
        print(f"    [OK] {rel}")

    def take_out(self, rel: str) -> None:
        """Retira um item nosso. O que foi editado vai para previous/."""
        path = self.inside(rel)
        if path is None:
            print(f"    [IGNORADO] {rel}: fora das pastas do MeshMind")
            return
        if path.is_symlink() or not path.exists():
            return
        # Com .claude/skills apontando para .agents/skills, os dois caminhos são a mesma pasta.
        in_use = {(self.target / r).resolve() for r in self.hashes}
        if path.resolve() in in_use:
            return
        edited = dir_digest(path) != self.old_hashes.get(rel)
        print(f"    [{'BACKUP' if edited else 'REMOVER'}] {rel}")
        if self.dry:
            return
        if edited:
            self.set_aside(path)
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        for folder in (path.parent, path.parent.parent):
            if folder == self.target or folder.is_symlink():
                break
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()

    # --- arquivos do usuário em que só um pedaço é nosso

    def doc_block(self, rel: str, block: str | None) -> None:
        path = self.target / rel
        text, newline = read_text(path) if path.is_file() else ("", "\n")
        before, after = text, ""
        if BEGIN_MARK in text and END_MARK in text:
            before, rest = text.split(BEGIN_MARK, 1)
            after = rest.split(END_MARK, 1)[1]
        elif block is None:
            return
        parts = [p.strip("\n") for p in (before, block or "", after) if p.strip()]
        updated = "\n\n".join(parts) + "\n" if parts else ""
        if updated == text:
            return
        print(f"    [OK] {rel}" if block else f"    [LIMPO] bloco MeshMind em {rel}")
        if self.dry:
            return
        if updated:
            write_text(path, updated, newline)
        else:
            path.unlink()

    def json_entry(self, rel: str, section: str, entry: dict[str, Any] | None) -> bool:
        """Liga ou tira o nosso servidor em um JSON do usuário. Devolve False se ele já tem outro."""
        path = self.target / rel
        data = read_json(path)
        servers = data.get(section)
        servers = dict(servers) if isinstance(servers, dict) else {}
        ours = self.state.get("mcp_entries", {}).get(rel)
        current = servers.get(MCP_NAME)
        # O usuário pode acrescentar campos, como env com BLENDER_BIN: eles ficam.
        ours_still = isinstance(current, dict) and any(
            known and all(current.get(k) == v for k, v in known.items()) for known in (ours, entry)
        )
        if current is not None and not ours_still and not self.force:
            print(f"    [MANTIDO] {rel}: já há um servidor '{MCP_NAME}' configurado por você")
            return False
        if entry is None:
            if current is None:
                return False
            del servers[MCP_NAME]
        else:
            entry = {**current, **entry} if ours_still else entry
            servers[MCP_NAME] = entry
        if current != entry:
            print(f"    [OK] {rel} (servidor MCP)" if entry else f"    [LIMPO] servidor MCP em {rel}")
            self.save_json(path, data, section, servers)
        return True

    def save_json(self, path: pathlib.Path, data: dict[str, Any], section: str, value: Any) -> None:
        data = {**data, section: value} if value else {k: v for k, v in data.items() if k != section}
        if self.dry:
            return
        if data and set(data) != {"$schema"}:
            write_json(path, data)
        elif path.is_file():
            path.unlink()

    def settings_hooks(self, wanted: dict[str, list[dict[str, Any]]]) -> None:
        """Troca só as entradas que chamam o nosso script; as do usuário ficam."""
        path = self.target / CLAUDE_SETTINGS
        data = read_json(path)
        before = data.get("hooks")
        before = before if isinstance(before, dict) else {}

        def without_ours(group: dict[str, Any]) -> dict[str, Any] | None:
            commands = group.get("hooks") or []
            kept = [c for c in commands if HOOK_FILE not in json.dumps(c)]
            if len(kept) == len(commands):
                return group
            return {**group, "hooks": kept} if kept else None

        merged = {
            event: [g for g in map(without_ours, groups) if g is not None]
            for event, groups in before.items()
        }
        for event, entries in wanted.items():
            merged[event] = [*merged.get(event, []), *entries]
        merged = {event: entries for event, entries in merged.items() if entries}
        if merged != before:
            print(f"    [OK] {CLAUDE_SETTINGS} (hooks)" if wanted else f"    [LIMPO] hooks em {CLAUDE_SETTINGS}")
            self.save_json(path, data, "hooks", merged)

    # --- ações

    def save_state(self, **choices: Any) -> None:
        if self.dry:
            return
        # Em caso de falha no meio, a ficha guarda também o que já estava instalado antes.
        self.state_dir.mkdir(parents=True, exist_ok=True)
        # A ficha vale para a equipe; as cópias e o estado dos hooks são desta máquina.
        write_text(self.state_dir / ".gitignore", f"{PREVIOUS_DIR}/\nhooks-state.json\n")
        write_json(
            self.state_file,
            {
                "schema": STATE_SCHEMA,
                "version": VERSION,
                **choices,
                "installed_paths": sorted(self.hashes),
                "instruction_files": self.docs,
                "hashes": self.hashes,
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
        )

    def preflight(self, agents: list[str]) -> None:
        """Lê tudo que será mesclado antes de copiar: ou dá para terminar, ou nada muda."""
        for key in agents:
            for rel in (AGENTS[key]["doc"], AGENTS[key].get("mcp"), CLAUDE_SETTINGS if key == "claude" else None):
                if rel is None or not (self.target / rel).is_file():
                    continue
                if not (self.target / rel).resolve().is_relative_to(self.target):
                    raise InstallError(f"{rel} é um link para fora do projeto. Instale no projeto de destino dele.")
                if not rel.endswith(".json"):
                    text = read_text(self.target / rel)[0]
                    begin, end = text.find(BEGIN_MARK), text.find(END_MARK)
                    if (begin < 0) != (end < 0) or end < begin:
                        raise InstallError(f"As marcas do bloco do MeshMind em {rel} estão quebradas. Apague o bloco e rode de novo.")
                    continue
                data = read_json(self.target / rel)
                for section in ("hooks",) if rel == CLAUDE_SETTINGS else ("mcpServers", "mcp"):
                    value = data.get(section, {})
                    good = isinstance(value, dict)
                    if good and section == "hooks":
                        good = all(isinstance(g, list) and all(isinstance(x, dict) for x in g) for g in value.values())
                    if not good:
                        raise InstallError(f"'{section}' em {rel} não está no formato esperado. Corrija e rode de novo.")
        folders = {STATE_DIR_NAME, *(d for key in agents for d in AGENTS[key].values() if d in OWNED_DIRS)}
        for rel in folders:
            for part in (pathlib.PurePosixPath(rel), *pathlib.PurePosixPath(rel).parents):
                path = self.target / part
                if path.exists() and not path.is_dir():
                    raise InstallError(f"{part} é um arquivo, e o instalador precisa de uma pasta com esse nome.")

    def install(self, agents: list[str], *, rules: bool, subagents: bool, hooks: bool, mcp: bool) -> None:
        self.preflight(agents)
        skills = list_source_skills()
        old_docs = list(self.state.get("instruction_files") or [])
        old_mcp = dict(self.state.get("mcp_entries") or {})
        mcp_entries: dict[str, Any] = {}
        choices = {
            "agents": agents,
            "include_rules": rules,
            "include_agents": subagents,
            "include_hooks": hooks,
            "include_mcp": mcp,
        }
        done = False
        try:
            for key in agents:
                spec = AGENTS[key]
                for skill in skills:
                    rel = f"{spec['skills']}/{skill.name}"
                    if rel not in self.hashes:
                        self.put(rel, skill, dir_digest(skill))
                texts = []
                if rules and "rules" in spec:
                    texts += [(f"{spec['rules']}/{r.name}", render_rule(r, key)) for r in list_source_rules()]
                if subagents:
                    texts += [(f"{spec['agents']}/{a.name}", render_agent(a, key)) for a in list_source_agents()]
                if hooks and "hooks" in spec:
                    texts.append((f"{spec['hooks']}/{HOOK_FILE}", read_text(SRC_HOOKS / HOOK_FILE)[0]))
                for rel, text in texts:
                    data = text.encode("utf-8")
                    self.put(rel, data, text_digest(data))
                if spec["doc"] not in self.docs:
                    self.doc_block(spec["doc"], build_instruction_block(skills))
                    self.docs.append(spec["doc"])
                if mcp and "mcp" in spec:
                    if key == "opencode" and (self.target / "opencode.jsonc").is_file():
                        print("    [NOTA] opencode.jsonc encontrado: ligue o servidor MCP à mão (docs/installation.md)")
                    else:
                        if key == "agy":
                            manifest = json.dumps(
                                {"name": MCP_NAME, "repository": REPO_URL},
                                indent=2,
                                ensure_ascii=False,
                            ) + "\n"
                            manifest_bytes = manifest.encode("utf-8")
                            self.put(AGY_PLUGIN_MANIFEST, manifest_bytes, text_digest(manifest_bytes))
                        entry = mcp_entry(key)
                        if self.json_entry(spec["mcp"], "mcp" if key == "opencode" else "mcpServers", entry):
                            mcp_entries[spec["mcp"]] = entry

            hook_rel = f"{AGENTS['claude']['hooks']}/{HOOK_FILE}"
            if "claude" in agents or (self.target / CLAUDE_SETTINGS).is_file():
                self.settings_hooks(hooks_config() if hook_rel in self.hashes else {})
            # O que uma versão ou escolha anterior deixou e esta não usa mais.
            for rel in sorted(set(self.old_hashes) - set(self.hashes)):
                self.take_out(rel)
            for rel in old_docs:
                if rel not in self.docs and rel in {a["doc"] for a in AGENTS.values()}:
                    self.doc_block(rel, None)
            for rel in old_mcp:
                if rel not in mcp_entries and rel in {a.get("mcp") for a in AGENTS.values()}:
                    self.json_entry(rel, "mcp" if rel == "opencode.json" else "mcpServers", None)
            done = True
        finally:
            if not done:
                self.hashes = {**self.old_hashes, **self.hashes}
                mcp_entries = {**old_mcp, **mcp_entries}
                self.docs = sorted({*old_docs, *self.docs})
            self.save_state(**choices, mcp_entries=mcp_entries)

    def remove(self) -> int:
        if not self.state:
            print("    Nada para remover (.meshmind-skills/install.json não encontrado ou ilegível).")
            return 1 if self.broken_state else 0
        self.preflight([a for a in self.state.get("agents") or [] if a in AGENTS])
        for rel in self.old_paths:
            self.take_out(rel)
        for spec in AGENTS.values():
            if spec["doc"] in (self.state.get("instruction_files") or []):
                self.doc_block(spec["doc"], None)
        for rel in self.state.get("mcp_entries") or {}:
            if rel in {a.get("mcp") for a in AGENTS.values()}:
                self.json_entry(rel, "mcp" if rel == "opencode.json" else "mcpServers", None)
        if not self.dry:
            plugin_dir = self.target / AGY_PLUGIN_DIR
            for folder in (plugin_dir, plugin_dir.parent, plugin_dir.parent.parent):
                if folder == self.target or folder.is_symlink():
                    break
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        if (self.target / CLAUDE_SETTINGS).is_file():
            self.settings_hooks({})
        if not self.dry:
            for name in (INSTALL_JSON, "hooks-state.json", ".gitignore"):
                (self.state_dir / name).unlink(missing_ok=True)
            if self.state_dir.is_dir() and not any(self.state_dir.iterdir()):
                self.state_dir.rmdir()
        return 0

    def check(self) -> int:
        if not self.state:
            print("    [FALTA] nenhuma instalação registrada nesta pasta")
            return 1
        print(f"    Instalação registrada: v{self.state.get('version')} para {', '.join(self.state.get('agents', []))}")
        problems = 0

        def look(ok: bool, good: str, bad: str) -> None:
            nonlocal problems
            problems += not ok
            print(f"    [{'OK' if ok else 'FALTA'}] {good if ok else bad}")

        for rel in self.old_paths:
            path = self.inside(rel)
            if path is None or not path.exists():
                look(False, "", f"{rel} sumiu")
            else:
                look(dir_digest(path) == self.old_hashes.get(rel), rel, f"{rel} foi alterado")
        for rel in self.state.get("instruction_files") or []:
            path = self.target / rel
            look(path.is_file() and BEGIN_MARK in read_text(path)[0], f"bloco em {rel}", f"bloco do MeshMind sumiu de {rel}")
        for rel in self.state.get("mcp_entries") or {}:
            data = read_json(self.target / rel)
            section = data.get("mcp" if rel == "opencode.json" else "mcpServers") or {}
            look(MCP_NAME in section, f"servidor MCP em {rel}", f"servidor MCP sumiu de {rel}")
        hook_rel = f"{AGENTS['claude']['hooks']}/{HOOK_FILE}"
        if hook_rel in self.old_paths:
            settings = json.dumps(read_json(self.target / CLAUDE_SETTINGS).get("hooks", {}))
            look(HOOK_FILE in settings, f"hooks em {CLAUDE_SETTINGS}", f"hooks sumiram de {CLAUDE_SETTINGS}")
        if self.state.get("version") != VERSION:
            print(f"    [NOTA] este instalador é da v{VERSION}: rode sem --conferir para atualizar")
        return 1 if problems else 0


# ---------------------------------------------------------------- dependências


def venv_python(base: pathlib.Path) -> pathlib.Path | None:
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        if (base / rel).is_file():
            return base / rel
    return None


def setup_clone(args: argparse.Namespace) -> None:
    """Prepara o ambiente de quem desenvolve o MeshMind. Em outro projeto o uvx cuida disso."""
    flags = [f"--{name}" for name in ("with-mcp", "with-open3d", "with-blender", "with-gltf-validator") if getattr(args, name.replace("-", "_"))]
    if not (args.install_deps or flags):
        return
    if not is_clone():
        print("    [AVISO] --install-deps e --with-* preparam um clone do MeshMind; aqui não têm efeito.")
        return
    if os.name == "nt":
        print('    [NOTA] No Windows, dentro do clone: uv venv && uv pip install -e ".[qa,dev]"')
        return
    command = ["bash", str(SETUP_ENV), *flags]
    print(f"==> {' '.join(command)}")
    if not args.simular and subprocess.run(command, check=False).returncode != 0:
        print("    [AVISO] setup_env.sh terminou com erro; veja a saída acima.")


def find_blender() -> str | None:
    """A mesma busca do servidor, sem copiar a lista de lugares."""
    path = ROOT / "src" / "meshmind" / "blender_bridge.py"
    if not path.is_file():
        return shutil.which("blender")
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from meshmind.blender_bridge import find_blender_executable

        return find_blender_executable()
    finally:
        sys.path.pop(0)


def print_dependencies(target: pathlib.Path) -> None:
    print("==> Dependências")

    def line(ok: bool, name: str, good: str, bad: str, *, optional: bool = False) -> None:
        print(f"    [{'OK' if ok else 'OPCIONAL' if optional else 'FALTA'}] {name} ({good if ok else bad})")

    blender = find_blender()
    line(bool(blender), "blender", str(blender), "instale o Blender 5.2 LTS ou defina BLENDER_BIN")
    uvx = shutil.which("uvx")
    line(bool(uvx), "uvx", str(uvx), "vem com o uv; roda o servidor MCP e os hooks")
    sculta = shutil.which("sculta") or shutil.which("npx")
    line(bool(sculta), "sculta", str(sculta), "instale o Node.js, que traz o npx, ou o sculta 0.6.0+", optional=True)
    if target == ROOT:
        python = venv_python(ROOT)
        for package in ("trimesh", "numpy", "scipy"):
            if python:
                probe = f"import importlib.util,sys;sys.exit(importlib.util.find_spec('{package}') is None)"
                ok = subprocess.run([str(python), "-c", probe], check=False).returncode == 0
            else:
                ok = importlib.util.find_spec(package) is not None
            line(ok, f"py:{package}", "ambiente do clone", "rode com --install-deps")


# ---------------------------------------------------------------- linha de comando


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Instalador do MeshMind: skills, rule, subagentes, hooks e MCP.")
    parser.add_argument("target", nargs="?", default=".", help="Pasta do projeto (padrão: pasta atual).")
    parser.add_argument("--para", type=parse_agents, help="Agentes: claude, opencode, agy ou todos.")
    parser.add_argument("--simular", action="store_true", help="Mostra o que faria, sem alterar arquivos.")
    parser.add_argument("--conferir", action="store_true", help="Confere os arquivos instalados. Sai com 1 se faltar algo.")
    parser.add_argument("--remover", action="store_true", help="Desfaz a instalação; o que você editou fica em previous/.")
    parser.add_argument("--forcar", action="store_true", help="Troca também arquivos seus de mesmo nome, guardando cópia.")
    for name, what in (("rules", "a rule"), ("agentes", "os subagentes"), ("hooks", "os hooks do Claude Code"), ("mcp", "o servidor MCP")):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--com-{name}", dest=f"use_{name}", action="store_true", default=None, help=f"Instala {what} (padrão).")
        group.add_argument(f"--sem-{name}", dest=f"use_{name}", action="store_false", help=f"Não instala {what}.")
    parser.add_argument("--sim", action="store_true", help="Aceito por compatibilidade: o instalador não faz perguntas.")
    parser.add_argument("--sem-deps", action="store_true", help="Aceito por compatibilidade: nada é instalado sem pedir.")
    parser.add_argument("--install-deps", action="store_true", help="Em um clone: prepara a .venv de desenvolvimento.")
    parser.add_argument("--with-mcp", action="store_true", help="Em um clone: também o SDK `mcp`.")
    parser.add_argument("--with-open3d", action="store_true", help="Em um clone: também o open3d.")
    parser.add_argument("--with-blender", action="store_true", help="Em um clone: também o Blender (MESHMIND_BLENDER_URL).")
    parser.add_argument("--with-gltf-validator", action="store_true", help="Em um clone: também o gltf-validator (npm global).")
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target = pathlib.Path(args.target).expanduser().resolve()
    if not target.is_dir():
        raise InstallError(f"A pasta {target} não existe.")
    if target == pathlib.Path.home().resolve():
        raise InstallError("Esta é a sua pasta pessoal. Entre na pasta do projeto e rode de novo.")
    if target != ROOT and (target / "src" / "meshmind").is_dir() and (target / ".agents" / "skills").is_dir():
        raise InstallError(
            "Esta pasta é um clone do próprio MeshMind. Para preparar o ambiente dele: "
            "MESHMIND_VERSAO=local sh install.sh --install-deps"
        )

    print(f"==> MeshMind v{VERSION} (destino: {target})")
    for skill in list_source_skills():
        parse_frontmatter(skill / "SKILL.md", ("name", "description"))
    installer = Installer(target, dry_run=args.simular, force=args.forcar)

    if args.conferir:
        code = 0 if target == ROOT else installer.check()
        print_dependencies(target)
        return code
    if args.remover:
        return installer.remove()

    setup_clone(args)
    if target == ROOT and not args.para:
        print("    Clone do MeshMind: skills e rules já estão em .agents/.")
        print_dependencies(target)
        return 0

    state = installer.state
    agents = args.para or [a for a in state.get("agents") or [] if a in AGENTS] or detect_agents(target)

    def choice(flag: bool | None, key: str) -> bool:
        return flag if flag is not None else bool(state.get(key, True))

    print(f"    Agentes: {', '.join(AGENTS[a]['label'] for a in agents)}{' | simulação' if args.simular else ''}")
    installer.install(
        agents,
        rules=choice(args.use_rules, "include_rules"),
        subagents=choice(args.use_agentes, "include_agents"),
        hooks=choice(args.use_hooks, "include_hooks"),
        mcp=choice(args.use_mcp, "include_mcp"),
    )
    if "agy" in agents:
        if choice(args.use_mcp, "include_mcp"):
            print(f"    [NOTA] No Antigravity o servidor MCP foi registrado no plugin {AGY_PLUGIN_DIR}/mcp_config.json.")
            print("           Para uso global em todos os projetos, copie para ~/.gemini/config/mcp_config.json (docs/installation.md).")
        else:
            print("    [NOTA] No Antigravity o servidor MCP pode ser ligado globalmente em ~/.gemini/config/mcp_config.json:")
            print("           " + json.dumps({"mcpServers": {MCP_NAME: mcp_entry("agy")}}))
    print_dependencies(target)
    print("==> Concluído. Abra o agente de novo nesta pasta para ele ler o que entrou.")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        return run(argv)
    except (InstallError, OSError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
