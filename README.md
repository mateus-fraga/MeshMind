# MeshMind

> Geração automatizada de modelos 3D a partir de **texto ou imagem**, utilizando o **Blender 5.2 LTS** e seu motor, com interface **MCP (Model Context Protocol)** e pipeline focado em **Games / PC** (`games_pc`).

![Status](https://img.shields.io/badge/status-fase%202%20conclu%C3%ADda-brightgreen)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Blender](https://img.shields.io/badge/Blender-5.2%20LTS-orange)
![MCP](https://img.shields.io/badge/interface-MCP-purple)

> **Status do projeto:** **Fases 1 e 2 concluídas (`v0.5.0`)** — núcleo MCP (`stdio`), perfil `games_pc`, segurança (`--disable-autoexec`, `blender_exec_python` *opt-in*), `.provenance.json`, *Quality Gate* (`bmesh`/`trimesh`/`scipy`/`gltf-validator`), integração **Sculta (`v0.6.0+`, MIT) → Blender**, **adaptadores neurais plugáveis** (`Pixal3D`, `TRELLIS.2`, `PartCrafter`, `TripoSR` MIT + *opt-in* `SF3D`/`Hunyuan3D`), **personagens** (esqueleto, pesos, roupa, pelo, animação e partes móveis), **Pixel Match**, **Prop Sheets**, *delighting* de albedo, validação perceptual/Chamfer, *bake* Cycles/ORM, preview 4 vistas e exportação `GLB`/`FBX` com verificação *round-trip*.

---

## Visão Geral

O **MeshMind** adota uma **arquitetura híbrida** orquestrada por um servidor **MCP**:

1. **Trilha Procedural / Agêntica (Blender nativo):** ferramentas tipadas usando `bpy`, `bmesh`, modificadores e *Geometry Nodes* para props *hard-surface*, peças modulares, móveis, cenários e ajustes precisos de escala/pivô.
2. **Trilha Neural (Adaptadores Image/Text-to-3D):** backends plugáveis (sem pesos incluídos no repositório) para formas orgânicas, criaturas, esculturas e reconstrução a partir de imagem de referência.
3. **Pipeline Unificado no Blender 5.2 LTS:** todo modelo gerado passa por **Reparo → Retopologia/LODs → UV Unwrap & Packing → Bake Cycles PBR/ORM → Quality Gate → Exportação (`GLB` / `FBX`)** acompanhado de `.provenance.json`.

---

## Perfil Inicial: `games_pc`

- **Formato principal:** `GLB` (glTF 2.0) com PBR `Metallic-Roughness` + empacotamento `ORM` (`R = AO`, `G = Roughness`, `B = Metallic`), e `FBX` opcional para Unreal/Unity.
- **Regras validadas:** escala em metros, transforms aplicados, pivô na base, sem *n-gons*/*non-manifold*/*floaters*, *texel density* consistente (`10.24 px/cm` baseline), *padding*/gutter proporcional à resolução e normal maps em OpenGL (`+Y`) ou DirectX (`-Y` para Unreal).
- **Extensível para múltiplos perfis:** `web_ar`, `mobile`, `vr`, `print_3d` (`.3mf`) e `vfx` (`.usd`/`.usdz`).

---

## Instalar

Precisa do **[Blender 5.2 LTS](https://www.blender.org/download/lts/)** e do **git**. O **Node.js** é recomendado: roda o Sculta, que faz a forma e as prévias. O instalador cuida do `uv` e do Python. Abra o terminal **na pasta do projeto** e rode:

**Linux e macOS**

```bash
curl -fsSL https://github.com/mateus-fraga/MeshMind/releases/latest/download/install.sh | sh
```

**Windows (PowerShell)**

```powershell
irm https://github.com/mateus-fraga/MeshMind/releases/latest/download/install.ps1 | iex
```

Com opções (ex.: escolher agentes):

```bash
curl -fsSL https://github.com/mateus-fraga/MeshMind/releases/latest/download/install.sh | sh -s -- --para claude,agy
```

Entram no projeto 5 skills, 3 subagentes, 1 rule, os hooks do Claude Code e o servidor MCP. O que já era seu não é trocado.

**Para atualizar, rode o mesmo comando.** Ele lembra as escolhas em `.meshmind-skills/install.json` e guarda em `.meshmind-skills/previous/` o que você editou.

Outros jeitos e detalhes: [instalação em detalhe](docs/installation.md) · [opções do instalador](docs/installation.md#opções) · [fechar uma versão](docs/installation.md#como-fechar-uma-nova-versão) · [conectar MCP no Antigravity](examples/mcp_config.json)

---

## Como usar

Peça com as suas palavras, por exemplo: *"faz uma mesa de centro de madeira e metal pro meu jogo na Unity"*.

```mermaid
flowchart LR
    A[Pedido] --> B[Ficha do modelo:<br>uso, aparência,<br>textura e peças]
    B --> C[Prévia da forma<br>no Sculta, em segundos]
    C --> D{Você gira o modelo<br>e aprova?}
    D -- muda --> C
    D -- sim --> E[UV e texturas<br>no Blender]
    E --> F{Você aprova<br>o material?}
    F -- muda --> E
    F -- sim --> G[LODs, exportação<br>e Quality Gate]
    G --> H[GLB ou FBX +<br>relatório]
```

Se preferir sem paradas, diga "pode fazer direto". Mesmo assim, ele pergunta o que faltar na ficha.

| | Nome | Para quê |
| :-- | :-- | :-- |
| Skill | `meshmind-asset` | **Comece por aqui.** Cria um prop do pedido à entrega, chamando as outras |
| Skill | `meshmind-shape` | Só a forma, em rodadas rápidas no Sculta ou a partir de uma imagem |
| Skill | `meshmind-finish` | Conserta, aplica texturas CC0, suas ou feitas com o ArtCraft, faz LODs, valida e exporta uma malha que já existe |
| Skill | `meshmind-character` | Guia personagens e criaturas de qualquer animal, estilo e engine: corpo, polígonos, roupa, pelo, esqueleto e animações. Também portas, rodas e outras partes que se movem |
| Skill | `meshmind-unity` | Leva o asset para a Unity: LOD Group, Mask Map, lightmap, Avatar |
| Skill | `meshmind-rig-check` | Acha por que um rig deforma mal |
| Subagente | `asset-shaper` | Faz a forma e as mudanças que você pede, e devolve a imagem e as dúvidas |
| Subagente | `asset-reviewer` | Olha as imagens sem ter feito o asset e aponta defeitos. Não corrige |
| Subagente | `asset-finisher` | Leva a forma aprovada até o arquivo final |
| Hooks | Claude Code | Perguntam antes de script solto no Blender e cobram o Quality Gate do que foi exportado, conferem o esqueleto e perguntam antes de aumentar o limite de triângulos combinado |

---

## Documentação

A especificação completa da arquitetura, regras de topologia/UV/PBR, contratos das ferramentas MCP, *Quality Gate*, armadilhas *headless* do Blender 5.2 LTS, política de licenciamento e roadmap em 3 fases está em:

- **[MESHMIND.md](./MESHMIND.md)**

Para criar ou mudar uma skill, siga **[docs/skills.md](./docs/skills.md)**: construção e validação.

Para criar modelos a partir de imagens, instale um gerador e ligue-o: **[docs/neural.md](./docs/neural.md)**.

Para esqueleto, roupa, pelo, animação e partes que se movem: **[docs/character.md](./docs/character.md)**.

Para fazer texturas com o ArtCraft: **[docs/artcraft.md](./docs/artcraft.md)**.

---

## Política de Licenciamento e Uso Comercial

- **Código do MeshMind:** licenciado sob **[Apache-2.0](./LICENSE)** (ver também **[NOTICE](./NOTICE)**).
- **Comercialização dos modelos 3D:** qualquer pessoa ou estúdio pode **usar e comercializar livremente** os modelos 3D gerados pelo pipeline padrão.
- **Pesos de IA:** este repositório **não** redistribui pesos de modelos. Backends padrão priorizam opções **`MIT`** (`TRELLIS.2` e `Pixal3D` em versões [sem o `nvdiffrast`](./docs/neural.md), `PartCrafter`, `TripoSR`), mantendo modelos com restrições territoriais ou de receita (`Hunyuan3D`, `SF3D`) apenas como *opt-in* com aviso explícito.
- **Sem código `GPL`/`AGPL` no núcleo:** ferramentas externas `GPL-3.0` (como o **Blender** e um worker opcional de **`PyMeshLab`**) operam apenas como subprocessos/CLI isolados.

---

## Roadmap

- **Fase 1 — Núcleo MCP + Blender + Pipeline `games_pc`** *(concluída)*
- **Fase 2 — Adaptadores Neurais (`Pixal3D`, `TRELLIS.2`, `PartCrafter`, `TripoSR`), *Pixel Match*, *Prop Sheets*, *Delighting* e Validação Perceptual** *(concluída)*
- **Fase 3 — Multi-Perfil (`web_ar`, `mobile`, `vr`, `print_3d`, `vfx`) e otimização avançada (KTX2, Meshopt/Draco)** *(próxima etapa)*

---

## Contribuindo

Sugestões e discussões sobre arquitetura são bem-vindas via *Issues* enquanto o projeto está em fase de especificação. Antes de enviar código no futuro, certifique-se de respeitar a política de licenciamento em [MESHMIND.md](./MESHMIND.md#33-política-de-licenciamento-open-source-e-garantia-comercial) (não incluir código `GPL`/`AGPL` nem pesos de modelos no repositório).
