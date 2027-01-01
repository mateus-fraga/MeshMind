"""The document that goes with a delivery, so that a skill or a person without MeshMind can import it."""

from __future__ import annotations

from typing import Any

ENGINES = ("unity", "unreal", "gltf")


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + " :-- |" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _number(value: float, pt: bool) -> str:
    text = f"{int(value) if float(value).is_integer() else value:,}"
    return text.translate(str.maketrans(",.", ".,")) if pt else text


def write_handoff(data: dict[str, Any], language: str = "en") -> str:
    """The document, from the same data that goes in the .json. Nothing here is measured: it only says it."""
    pt = language == "pt"

    def t(portuguese: str, english: str) -> str:
        return portuguese if pt else english

    def n(value: float) -> str:
        return _number(value, pt)

    size, parts, lods = data["size_m"], data["parts"], data.get("lods")
    rig, clips = data["skeleton"], data["clips"]
    quality, legal = data["quality"], data["license"]
    name = data["name"]
    out = [f"# {t('Entrega', 'Handoff')}: {name}", ""]
    out += [t(
        "Este documento se basta: dá para importar o modelo sem conhecer a ferramenta que o fez. "
        f"Os mesmos dados, para um programa ler, estão em `{name}.handoff.json`.",
        "This document is enough on its own: the model can be imported without knowing the tool that made it. "
        f"The same data, for a program to read, is in `{name}.handoff.json`.",
    ), ""]
    if not quality["passed"]:
        out += [t("> **Não importe ainda.** O modelo foi reprovado na conferência: veja \"Conferência\".",
                  "> **Do not import yet.** The model failed its checks: see \"Checks\"."), ""]
    if legal["commercial_safe"] is not True:
        out += [t("> **Uso comercial não liberado.** Veja \"Licença\" antes de publicar.",
                  "> **Not cleared for commercial use.** See \"License\" before publishing."), ""]

    out += [f"## {t('Arquivos', 'Files')}", ""]
    out += _table([t("Arquivo", "File"), t("Para quê", "What for")], [[f"`{f['path']}`", f["for"]] for f in data["files"]])

    out += [f"## {t('Medidas', 'Measures')}", ""]
    out += [
        f"- {t('Tamanho', 'Size')}: {n(size['height'])} m {t('de altura', 'high')}, {n(size['width'])} m {t('de largura', 'wide')}, {n(size['depth'])} m {t('de fundo', 'deep')}. "
        + t("Confira isso na engine primeiro: erro de 100 vezes é a escala da importação.", "Check this in the engine first: 100 times off means the import scale."),
        "- " + t("Ponto mais baixo", "Lowest point") + f": {n(data['lowest_point_m'])} m. " + t("O zero é o chão.", "Zero is the ground."),
        "- " + t("FBX: eixo Y para cima. GLB: o padrão do glTF, em metros.", "FBX: Y up. GLB: the glTF standard, in meters."), "",
    ]
    levels = sorted({k for p in parts for k in p["triangles"]}, key=lambda k: int(k[3:]))
    rows = [[f"`{p['name']}`", *(n(p["triangles"][k]) if k in p["triangles"] else "—" for k in levels), ", ".join(f"`{m}`" for m in p["materials"])] for p in parts]
    if len(parts) > 1:
        rows.append([f"**{t('Total', 'Total')}**", *(n(sum(p["triangles"].get(k, 0) for p in parts)) for k in levels), ""])
    out += [f"## {t('Partes e triângulos', 'Parts and triangles')}", "", *_table([t("Parte", "Part"), *levels, "Material"], rows)]
    for p in parts:
        if p["hidden_by_clothes"]:
            out += [t(f"- `{p['name']}` é pele coberta pela roupa: comece com ela desligada, e ligue quando a roupa sair.",
                      f"- `{p['name']}` is skin under the clothes: start with it off, and turn it on when the clothes come off.")]
        if p["blend_shapes"]:
            out += [f"- `{p['name']}`, {t('formas de rosto', 'blend shapes')}: {', '.join(f'`{b}`' for b in p['blend_shapes'])}"]
    if data["collision"]:
        out += ["- " + t("Colisão, que não se desenha", "Collision, never drawn") + ": " + ", ".join(f"`{c}`" for c in data["collision"])]
    if rig is None and len(parts) > 1:
        out += ["- " + t("Posição de cada parte, em metros, no Blender (Z para cima)", "Position of each part, in meters, in Blender (Z up)") + ": "
                + "; ".join(f"`{p['name']}` {tuple(p['position_m'])}" for p in parts)]
    if out[-1]:
        out += [""]

    if len(levels) > 1:
        out += _lod_section(data, lods, levels, t, n)
    if data["materials"]:
        out += _material_section(data, t)
    if rig:
        out += [f"## {t('Esqueleto', 'Skeleton')}", "",
                f"- `{rig['name']}`, {rig['bones']} {t('ossos', 'bones')}, {t('raiz', 'root')} {', '.join(f'`{r}`' for r in rig['roots'])}. "
                + t("No máximo 4 ossos por vértice.", "At most 4 bones per vertex."),
                "- " + t("Faltam para o Humanoid da Unity", "Missing for a Unity Humanoid") + ": " + ", ".join(rig["humanoid_missing"])
                if rig["humanoid_missing"] else
                "- " + t("Tem os 15 ossos que o Humanoid da Unity pede. Rabo, orelhas e outros ossos a mais não entram no Humanoid: os clipes que os movem pedem Generic.",
                         "Has the 15 bones a Unity Humanoid asks for. Tail, ears and other extra bones are not part of a Humanoid: clips that move them need Generic."),
                ""]
    if clips:
        rows = []
        for c in clips:
            loop = {True: t("sim", "yes"), False: t("não", "no"), None: t("**não fecha**: o fim é diferente do começo", "**does not close**: the end differs from the start")}[c["loop"]]
            travel = t("fica no lugar", "stays in place") if c["travel_m"] < 0.1 else f"{t('anda', 'travels')} {n(c['travel_m'])} m"
            rows.append([f"`{c['name']}`", n(c["seconds"]), loop, travel])
        out += [f"## {t('Animações', 'Animations')}", "", *_table([t("Clipe", "Clip"), t("Segundos", "Seconds"), t("Repete", "Loops"), t("Movimento", "Travel")], rows)]
        if any(c["travel_m"] >= 0.1 for c in clips):
            out += [t("Um clipe que anda precisa de uma escolha: ou o deslocamento move o personagem no jogo (root motion), ou ele é travado e o código move.",
                      "A clip that travels needs a choice: either it moves the character in the game (root motion), or it is locked and the code moves the character."), ""]
    if data["part_clips"]:
        out += [f"## {t('Animações', 'Animations')}", "", ", ".join(f"`{c}`" for c in data["part_clips"]), ""]

    if "unity" in data["engines"]:
        out += _unity_section(data, levels, t)
    if "unreal" in data["engines"]:
        out += _unreal_section(data, levels, t)

    out += [f"## {t('Conferência', 'Checks')}", ""]
    out += [f"- {t('Resultado', 'Result')}: **{t('aprovado', 'passed') if quality['passed'] else t('reprovado', 'failed')}**."]
    out += [f"- {i['severity']}: {i['message']}" for i in quality["issues"]]
    out += [f"- {t('Não conferido', 'Not checked')}: {', '.join(quality['not_checked'])}.",
            "- " + t("**Ninguém abriu este modelo na engine.** Só diga que funciona depois de abrir.", "**Nobody has opened this model in the engine.** Say that it works only after opening it."), ""]
    out += [f"## {t('Licença', 'License')}", "",
            f"- {t('Registrada como', 'Recorded as')}: {legal['license']}. {t('Uso comercial', 'Commercial use')}: "
            + {True: t("liberado", "cleared"), False: t("**não liberado**", "**not cleared**")}.get(legal["commercial_safe"], t("**não se sabe**", "**unknown**")) + "."]
    out += [f"- {s.get('file', '?')} ({s.get('kind', '?')}): {s.get('license', 'unknown')}" for s in legal["sources"]]
    out += [f"- {note}" for note in legal["notes"]] + [""]
    if data["notes"]:
        out += [f"## {t('Combinado com o usuário', 'Agreed with the user')}", "", *(f"- {x}" for x in data["notes"]), ""]
    return "\n".join(out).rstrip() + "\n"


def _lod_section(data: dict[str, Any], lods: dict[str, Any] | None, levels: list[str], t: Any, n: Any) -> list[str]:
    out = [f"## {t('Níveis de detalhe (LOD)', 'Levels of detail (LOD)')}", ""]
    if not lods:
        return [*out, t("As trocas não foram medidas. Ajuste com a câmera do jogo.", "The switches were not measured. Adjust them with the camera of the game."), ""]
    usable = [s for s in lods["switches"] if s["screen_height"]]
    rows = [[f"LOD{s['from']} → LOD{s['to']}", f"{n(round(s['screen_height'] * 100, 1))}%", s["object_px"], f"{n(s['distance_m'])} m", f"`{s['screen_height']}`", f"`{s['sphere_screen_size']}`"] for s in usable]
    out += [t(
        f"Medido comparando as imagens de cada nível no tamanho em que aparecem na tela, com {lods['screen_height_px']} px de altura e câmera de {n(lods['camera_fov_deg'])}° na vertical. "
        "É o maior tamanho em que a troca quase não se nota: trocar mais perto aparece, trocar mais longe gasta à toa.",
        f"Measured by comparing pictures of each level at the size they have on a screen {lods['screen_height_px']} px high, with a vertical field of view of {n(lods['camera_fov_deg'])}°. "
        "It is the largest size at which the change is hardly noticed: closer shows, farther wastes.",
    ), ""]
    if rows:
        out += _table([t("Troca", "Switch"), t("Altura na tela", "Height on screen"), "px", t("Distância", "Distance"), "Unity", "Unreal"], rows)
    out += [t("A distância só vale para esse campo de visão. A altura na tela vale para qualquer um.", "The distance holds for that field of view only. The height on screen holds for any."), ""]
    if lods["camera_distances"]:
        out += _table([t("Câmera a", "Camera at"), t("Tamanho na tela", "Size on screen"), t("Nível", "Level")],
                      [[f"{n(c['distance_m'])} m", f"{c['object_px']} px", f"LOD{c['level']}"] for c in lods["camera_distances"]])
    return [*out, *(f"- {w}" for w in lods["warnings"]), *([""] if lods["warnings"] else [])]


def _material_section(data: dict[str, Any], t: Any) -> list[str]:
    uses = {"base_color": t("cor", "color"), "normal": t("relevo (normal)", "normal"), "roughness": t("aspereza", "roughness"), "metallic": t("metal", "metallic"),
            "alpha": t("transparência", "transparency"), "emission": t("brilho próprio", "emission"), "occlusion": t("sombra de contato", "occlusion")}
    rows = []
    for m in data["materials"]:
        for x in m["maps"]:
            what = t("ORM: R = oclusão, G = aspereza, B = metal", "ORM: R = occlusion, G = roughness, B = metallic") if x.get("packed") else ", ".join(uses[u] for u in x["used_as"])
            rows.append([f"`{m['name']}`", f"`{x['file']}`", what, f"{x['size'][0]}", t("sim", "yes") if x["srgb"] else t("não", "no")])
    out = [f"## {t('Materiais e texturas', 'Materials and textures')}", ""]
    if rows:
        out += _table(["Material", t("Arquivo em `textures/`", "File in `textures/`"), t("O que é", "What it is"), "px", "sRGB"], rows)
        out += [t("O relevo está no padrão OpenGL (+Y): a Unity lê assim, e a Unreal pede o canal verde invertido.",
                  "Normal maps are OpenGL (+Y): Unity reads them as they are, and Unreal needs the green channel flipped."), ""]
    plain = [m["name"] for m in data["materials"] if not m["maps"]]
    if plain:
        out += [t("Só cor lisa, sem textura", "Flat color, no texture") + ": " + ", ".join(f"`{p}`" for p in plain) + ".", ""]
    two = [m["name"] for m in data["materials"] if m["two_sided"]]
    if two and any(p["open_surface"] for p in data["parts"]):
        out += [t("Precisa aparecer dos dois lados (pelo, tecido): ligue **Two Sided** / **Render Face: Both** em ", "Has to show from both sides (fur, cloth): turn on **Two Sided** / **Render Face: Both** in ")
                + ", ".join(f"`{m}`" for m in two) + ".", ""]
    return out


def _unity_section(data: dict[str, Any], levels: list[str], t: Any) -> list[str]:
    files = [f"`{f['path']}`" for f in data["files"] if f["engine"] == "unity"]
    steps = [t(f"Copie {', '.join(files)} e a pasta `textures/` para dentro de `Assets/`.", f"Copy {', '.join(files)} and the folder `textures/` into `Assets/`."),
             t("Aba **Model**: Scale Factor 1, Convert Units ligado, Bake Axis Conversion ligado, Normals: Import, Tangents: Calculate Mikktspace.",
               "**Model** tab: Scale Factor 1, Convert Units on, Bake Axis Conversion on, Normals: Import, Tangents: Calculate Mikktspace.")]
    if data["skeleton"]:
        steps += [t("Aba **Rig**: **Generic** para usar os clipes daqui com todos os ossos. **Humanoid** só para trocar clipes com outros personagens, se o esqueleto tiver os ossos.",
                    "**Rig** tab: **Generic** to use these clips with every bone. **Humanoid** only to share clips with other characters, if the skeleton has the bones.")]
    if data["clips"]:
        steps += [t("Aba **Animation**: ligue **Loop Time** só nos clipes marcados com \"sim\" em Repete. O nome pode vir com o do esqueleto na frente.",
                    "**Animation** tab: turn on **Loop Time** only for the clips marked \"yes\" under Loops. The name may come with the one of the skeleton in front.")]
    masks = [x["unity_mask_map"] for m in data["materials"] for x in m["maps"] if x.get("unity_mask_map")]
    if data["materials"]:
        steps += [t("Aba **Materials**: Extract Materials. Cor no Base Map. Na textura de relevo, Texture Type: **Normal map**.",
                    "**Materials** tab: Extract Materials. Color in Base Map. For the normal texture, Texture Type: **Normal map**.")]
    if masks:
        names = ", ".join(f"`{m}`" for m in masks)
        steps += [t(f"{names} já está no formato da Unity (R = metal, G = oclusão, A = lisura). Desligue **sRGB**. HDRP: no Mask Map. URP Lit: a mesma imagem em Metallic Map e em Occlusion Map.",
                    f"{names} is already in the format of Unity (R = metallic, G = occlusion, A = smoothness). Turn **sRGB** off. HDRP: in Mask Map. URP Lit: the same image in Metallic Map and in Occlusion Map.")]
    lods = data.get("lods")
    values = [s["screen_height"] for s in lods["switches"] if s["screen_height"]] if lods else []
    if len(levels) > 1:
        steps += [t("A Unity cria o **LOD Group** pelos nomes `_LOD0`, `_LOD1`. Confira se cada nível tem todas as partes: se faltar uma, arraste-a para o nível dela.",
                    "Unity makes the **LOD Group** from the names `_LOD0`, `_LOD1`. Check that each level has every part: drag a missing one into its level.")]
    if values:
        pairs = ", ".join(f"LOD {i} = `{v}`" for i, v in enumerate(values))
        steps += [t(f"No LOD Group, a porcentagem em que cada nível termina: {pairs} (no código, `screenRelativeTransitionHeight`, de 0 a 1). No último nível, o valor é onde o modelo some: isso é escolha do jogo.",
                    f"In the LOD Group, where each level ends: {pairs} (in code, `screenRelativeTransitionHeight`, from 0 to 1). For the last level, the value is where the model disappears: that is a choice of the game."),
                  t("Veja o **LOD Bias** em Project Settings > Quality. Os valores valem com 1. Com 2, a troca acontece na metade do tamanho: multiplique os valores por 2.",
                    "Look at **LOD Bias** in Project Settings > Quality. The values are for 1. With 2, the switch happens at half the size: multiply the values by 2.")]
    return ["## Unity", "", *(f"{i}. {s}" for i, s in enumerate(steps, 1)), ""]


def _unreal_section(data: dict[str, Any], levels: list[str], t: Any) -> list[str]:
    own = [f["path"] for f in data["files"] if f["engine"] == "unreal"]
    base = [f"`{p}`" for p in own if p.endswith("_LOD0.fbx") or "_LOD" not in p]
    rest = [f"`{p}`" for p in own if f"`{p}`" not in base]
    kind = "Skeletal Mesh" if data["skeleton"] else "Static Mesh"
    steps = [t(f"Importe {', '.join(base)} como **{kind}**.", f"Import {', '.join(base)} as **{kind}**.")
             + (t(" Ligue **Import Animations**. As partes viram uma malha só.", " Turn on **Import Animations**. The parts become one mesh.") if data["skeleton"] else "")]
    if rest:
        steps += [t(f"Abra a malha e, em **LOD Settings > LOD Import**, escolha Import LOD Level 1, 2...: {', '.join(rest)}. É um arquivo por nível porque o FBX do Blender não leva o grupo de LOD que a Unreal procura.",
                    f"Open the mesh and, in **LOD Settings > LOD Import**, choose Import LOD Level 1, 2...: {', '.join(rest)}. One file per level, because an FBX from Blender does not carry the LOD group that Unreal looks for.")]
    lods = data.get("lods")
    values = [(s["to"], s["sphere_screen_size"]) for s in lods["switches"] if s["screen_height"]] if lods else []
    if values:
        pairs = ", ".join(f"LOD{i} = `{v}`" for i, v in values)
        steps += [t(f"Desligue **Auto Compute LOD Distances**, se aparecer, e ponha o **Screen Size** em que cada nível começa: {pairs}. LOD0 fica em 1. Já está convertido para a esfera que a Unreal usa. Confira a distância da tabela na janela da malha: a conta não foi testada na Unreal.",
                    f"Turn off **Auto Compute LOD Distances**, if it is there, and set the **Screen Size** at which each level starts: {pairs}. LOD0 stays at 1. It is already converted to the sphere Unreal uses. Check the distance of the table in the mesh window: the formula was not tested in Unreal.")]
    if data["materials"]:
        steps += [t("Importe `textures/`. No relevo: Compression **Normalmap** e **Flip Green Channel** ligado. No ORM: **sRGB** desligado, Compression **Masks**, e no material R em Ambient Occlusion, G em Roughness, B em Metallic. Os arquivos `_MaskMap` são da Unity: ignore.",
                    "Import `textures/`. Normal: Compression **Normalmap** and **Flip Green Channel** on. ORM: **sRGB** off, Compression **Masks**, and in the material R to Ambient Occlusion, G to Roughness, B to Metallic. The `_MaskMap` files are for Unity: ignore them.")]
    if data["skeleton"]:
        steps += [t(f"Se aparecer um osso `{data['skeleton']['name']}` acima da raiz, é o objeto do esqueleto no Blender. Não atrapalha os clipes daqui, mas um clipe de fora pede retarget.",
                    f"A bone `{data['skeleton']['name']}` above the root is the object of the skeleton in Blender. It does no harm to these clips, but a clip from elsewhere needs a retarget.")]
    return ["## Unreal", "", *(f"{i}. {s}" for i, s in enumerate(steps, 1)), ""]
