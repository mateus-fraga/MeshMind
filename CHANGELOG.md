# Changelog

## 0.5.0

Personagens, criaturas e partes que se movem: skill, ferramentas e conferência.

**Skill nova: `meshmind-character`**

- Guia personagens e criaturas de **qualquer animal, estilo e engine**. Animal, estilo e engine são perguntas da ficha, nunca um padrão.
- Referências por assunto: corpo e regiões, polígonos, esqueleto e pesos, roupas que trocam, tecido, pelo, animações, modelos de IA, partes que se movem, engines, fontes e licenças. Há uma ficha preenchida como exemplo.
- Cada afirmação diz se vem de uma fonte, de medição nossa, de costume da área, se é proposta ou se ninguém testou.
- Só entra o que permite uso particular e comercial.

**Ferramentas novas, sem IA**

- **Esqueleto:** `rig_landmarks` mostra as juntas dentro do corpo, e `rig_create` faz o esqueleto e os pesos. O focinho fica preso à cabeça, e não ao pescoço. Há modelos para bípede, quatro patas e ave, e cadeias de ossos para cauda, orelhas, dedos, asas ou uma cobra. `rig_rename_bones` acerta os nomes de um esqueleto de fora.
- **Poses:** `rig_pose_test` dobra o personagem, mede rasgos, perda de volume e roupa atravessada, e mostra uma folha de imagens.
- **Roupa:** `garment_from_body`, com barras e punhos retos, `rig_transfer_weights` e `body_hide_covered`, que separa a pele escondida sem abrir a borda, nem nos LODs.
- **Pelo:** `fur_tufts` faz tufos que seguem o corpo, com o material, a cor e a luz da pele embaixo de cada um, e LODs próprios. `near` limita o pelo a uma parte, como as bochechas.
- **Animação:** `clip_import` passa um BVH, GLB ou FBX de outro esqueleto, com cauda e orelhas acompanhando, e acha sozinho o ciclo de passos dentro de uma caminhada ou corrida longa. `clip_create` escreve uma a partir de poses. `clip_preview` mostra os quadros.
- **Objetos:** `part_set_joint` põe o pivô de portas, gavetas e rodas, com eixo, limites e animação.

**Texturas de roupa com o ArtCraft, sem IA**

- `texture_create` ganhou 13 tecidos, em três estilos: realista (jeans, tricô, couro, veludo, brocado), cartunesco (pano, tricô, couro) e maluco (galáxia, ilusão de ótica, escamas de arco-íris, magma, retalhos). Todos aceitam outra cor.
- Repetem sem emenda, e os LODs da malha usam a mesma textura. A referência diz a que distância cada detalhe some.
- Galáxia e magma trazem também o mapa de brilho, que por enquanto se liga à mão na engine.

**Modelos de IA para esqueleto e movimento**

- `neural_rig_mesh` (UniRig) e `neural_make_motion` (Kimodo), opcionais. Os modelos do Kimodo sem uso comercial são recusados. [docs/character.md](docs/character.md) mostra como ligar.
- Nenhum dos geradores da Fase 2 cria esqueleto. A skill lista os outros modelos abertos e por que ficaram de fora.
- O Kimodo não abre com pouca memória livre no computador, para não travá-lo.

**Várias imagens, um modelo**

- Frente, costas e lados do mesmo personagem entram juntos em `neural_generate_asset`, com `views`, e saem como **um** modelo. Antes, uma folha com duas vistas virava dois personagens.
- `neural_split_views` corta a folha em uma imagem por lado, na mesma escala, mesmo quando as mãos se encostam. Nesse caso, avisa.
- Uma imagem com mais de uma figura é recusada antes de usar a placa de vídeo. Um gerador que só lê uma imagem recusa os outros lados, em vez de ignorá-los.
- Funciona com o trellis.cpp (MIT, sem partes não comerciais) e com o Pixal3D. [docs/neural.md](docs/neural.md) mostra como ligar.
- A skill pede braços abertos e mãos longe do corpo: o que se encosta na imagem nasce colado na malha.

**Do rascunho de IA ao personagem**

- `mesh_generate_lods` avisa quando um LOD para antes do pedido, o que acontece com malhas rasgadas. Antes, ficava em silêncio.
- `mesh_rebuild` conserta o rascunho de um personagem, sem IA: fecha buracos, separa o que só se encosta (mão e coxa, cauda e perna) usando os pontos do esqueleto, tira o pelo grudado e reduz. Mãos, pés e rosto ficam.
- `rig_create` sabe de qual parte é cada ponto de um corpo refeito: a mão ao lado da coxa não puxa a pele dela.
- A skill traz o caminho medido em um lobo gerado por IA, da imagem ao personagem que se move.

**Rosto que fala e pisca**

- `face_landmarks` e `face_create` abrem uma boca fechada na linha dos lábios, com interior, gengiva, dentes em cima e embaixo e língua, e criam pálpebras escondidas sob a pele. Serve para focinho e para rosto humano.
- **Nada é cortado antes de o usuário ver a linha em uma imagem e concordar.** A linha pode seguir lábios curvos.
- Ossos da mandíbula, língua, olhos e pálpebras, e as mesmas expressões como formas: 4 bocas ou as 15 de fala, piscar, sorriso, triste, medo, rosnado e sobrancelhas.
- Os dentes seguem a ordem real: fechada, a presa de baixo fica na frente da de cima. A referência `face.md` traz as fontes, e diz o que não foi encontrado.
- As expressões chegam no GLB, no FBX e em todos os LODs. O FBX não grava mais, dentro de cada animação, as que não se movem: uma caminhada seguraria a boca fechada no jogo.

**Esqueleto fora do corpo agora para**

- `rig_create` e `mesh_rebuild` param, sem fazer nada, quando um ponto está fora do corpo, e dizem qual e por quantos centímetros. Antes, só avisavam. `rig_landmarks` marca esses pontos em rosa.

**LOD pela câmera do jogo**

- A ficha pergunta a distância mais perto, a comum e a mais longe, o campo de visão e a tela.
- `lod_compare` compara os níveis no tamanho em que aparecem na tela e diz onde cada um entra sem ser notado, com os valores da Unity e da Unreal. Avisa quando um nível aparece demais, economiza pouco ou nunca seria usado.

**Entrega com documento**

- `asset_handoff` escreve uma pasta para outra skill, programa ou pessoa importar: FBX para a Unity (todos os níveis em um arquivo) e para a Unreal (um arquivo por nível), GLB, texturas, Mask Map e um documento que se explica sozinho, em `.md` e `.json`, em português ou inglês.
- `asset_export` aceita um nível só (`lods: "lod1"`) e pode deixar as animações de fora (`clips: false`).

**Limite de polígonos combinado, não imposto**

- Em `character` e `boss`, o número do perfil virou sugestão: passar dele gera aviso, não erro.
- `asset_validate` recebe `tris_max` e `part_limits`, com o que foi combinado com o usuário. O relatório traz os triângulos por peça.

**`rig_inspect`**

- Lê um GLB sem o Blender: vértices sem peso, soma dos pesos, mais de 4 ossos por vértice, raízes, pares esquerdo e direito, escala, nomes de um Humanoid, clipes em loop que não fecham e peças que se movem. O `asset_validate` também roda essa conferência.
- `not_checked` diz o que o arquivo não prova, como a deformação nas poses.
- Os LODs de uma malha com esqueleto saem com no máximo 4 ossos por vértice. Antes, chegavam a 7.

**Um modelo de IA por vez na placa de vídeo**

- Antes de abrir um modelo, `neural_generate_asset` confere se outro agente ou outra conversa já abriu um e **espera ele terminar**. A vez é liberada quando o modelo termina, inclusive se ele travar.
- Reconhece também modelos abertos por você, como no Ollama ou no ComfyUI. Espera, e pede que você feche se estiver parado.
- `gpu_status` mostra quem usa a placa, e `meshmind gpu run` põe na mesma fila os modelos sem ferramenta no MeshMind, como o Kimodo e o UniRig.

**Rules e hooks**

- Rule `characters.md`.
- Um modelo de IA conhecido, aberto pelo terminal fora da fila, é bloqueado, e o agente recebe o comando certo.
- Os hooks perguntam antes de aumentar um limite combinado, cobram um esqueleto reprovado e lembram que o do FBX precisa ser conferido em um GLB.

## 0.4.1

Correções da Fase 2, encontradas rodando cada ferramenta com casos reais e lendo o código dos geradores.

**Licença: assets marcados como comerciais sem poder**

- **Fundo da imagem:** Pixal3D, TRELLIS.2 e TripoSR removem o fundo com o RMBG-2.0 (CC BY-NC), e `background_remover` não chegava até eles. Agora a imagem precisa vir recortada, ou o MeshMind recorta com o `rembg`. Sem isso, a geração é recusada ou, com `accept_restricted_license`, marcada como não comercial.
- **A imagem de entrada conta:** `image_license_id` em `neural_generate_asset`. No Pixel Match, `license_id` não é mais `own-work` por conta própria. Sem licença, o asset sai com `commercial_safe: false`.
- `source_licenses` em `asset_export` completa a licença que faltou, sem gerar de novo. `CC0`, `MIT License` e parecidos são entendidos, e CC BY entra com o aviso de citar o autor.
- **Importar depois não limpa a licença:** a malha gerada leva um `.sources.json`, lido por `scene_import_mesh`.
- **Exportação do GLB:** as versões oficiais do Pixal3D e do TRELLIS.2 usam o `nvdiffrast`, de licença não comercial, e agora são recusadas ou marcadas como não comerciais. [docs/neural.md](docs/neural.md) mostra duas versões MIT sem ele, que o MeshMind reconhece.
- Catálogo corrigido com as restrições de cada gerador.

**Pixel Match**

- A textura antiga seguia o UV velho e saía embaralhada no novo. A cor lisa do material escurecia. Só o primeiro material mudava, e outro objeto com o mesmo material mudava junto.
- Faces planas recebem a imagem até o canto. O fundo liso da imagem não é mais pintado no objeto. A margem não invade peças vizinhas do UV.
- Objeto oculto, malha compartilhada e material ligado ao objeto funcionam. Pontos soltos na imagem não mudam o enquadramento, e uma imagem que cobre pouco do lado visível gera aviso.
- `frame_objects` para imagens que mostram várias peças, e aviso quando a proporção não bate com a vista.

**Geradores**

- Arquivo de uma execução antiga não passa mais por resultado novo, e uma falha não apaga a malha que existia. Página de erro com nome `.glb` é recusada.
- Erro de digitação em uma variável `MESHMIND_*_CMD` não derruba mais o servidor inteiro.
- `{output_dir}` e `MESHMIND_*_CWD`, sem os quais TripoSR, SF3D e PartCrafter não funcionavam. Caminhos do Windows com `\` funcionam.
- O tempo limite encerra também os processos filhos, que ficavam ocupando a GPU. O gerador não lê mais as mensagens do MCP.

**Outras ferramentas**

- **`delight_albedo`** não cria mais degraus: um tom claro podia sair mais escuro que o vizinho. Azul-marinho e vinho não viram mais azul e vermelho puros.
- **Folhas de props:** células vazias ficam de fora, a grade não perde os últimos pixels, `names` dá o nome de cada prop, e um prefixo não grava mais fora da pasta. CMYK e foto girada funcionam.
- **`neural_perceptual_check`** compara o objeto, sem o fundo, com silhueta e estrutura. Uma malha comparada com ela mesma dá zero. CLIP e LPIPS eram anunciados, mas nunca foram usados: a documentação agora diz isso.
- `pillow` entrou no extra `qa`: sem ele, as folhas de props falhavam na instalação padrão.
- **UV:** uma textura que não é quadrada esmagava o UV inteiro (defeito desde a 0.3.0). **Prévia:** imagem larga não corta mais o objeto.

**Novidades**

- **Girar o modelo:** `model_viewer` grava uma página que abre no computador e no celular, sem internet: vistas, malha, medidas, uma pessoa para comparar o tamanho, e as peças juntas ou separadas. Todas as rodadas ficam na mesma página. `sculta_preview` ganhou `glb_out`.
- **Texturas com o ArtCraft:** `texture_create` faz madeira, metal, pedra e tecido com o MaterialCraft, na cor e no desgaste pedidos, ou usa um material feito nele pelo usuário. `meshmind artcraft install` baixa o programa e confere o SHA-256. Guia em [docs/artcraft.md](docs/artcraft.md). O exemplo `examples/materialcraft/` virou parte do programa.
- **Pastas:** `asset_folder` cria as pastas de cada asset e guarda o que ficou solto na raiz, sem apagar nem substituir nada.

**Skills**

- `asset-shaper` também faz a forma a partir de uma imagem, e a ficha pergunta de quem ela é.
- **Pastas:** cada asset tem `delivery/`, `source/`, `textures/`, `preview/` e `work/`, com só a ficha na raiz.
- Guia [docs/neural.md](docs/neural.md): como ligar cada gerador, comandos e licenças.

**Mudanças de comportamento:** o arquivo gerado precisa terminar em `.glb`; Pixal3D, TRELLIS.2 e TripoSR recusam imagem sem transparência quando não há `rembg`; sem licença da imagem, o asset não é comercial; `coverage_ratio` do Pixel Match é a parte do UV usado, e não da textura inteira; `next_pipeline_steps` vem vazio quando a geração falha.

## 0.4.0

Fase 2 concluída (adaptadores neurais plugáveis, *Pixel Match*, *Prop Sheets*, *delighting* e validação perceptual) + correção do protocolo MCP e instalação automática no Antigravity.

**Fase 2 — Trilha Neural (`Apache-2.0`, sem pesos no repositório)**

- **Catálogo e registro de backends (`meshmind.neural`):** padrões comercialmente seguros sob licença `MIT` (`pixal3d`, `trellis2`, `partcrafter`, `triposr`) separados de backends restritos *opt-in* (`sf3d`, `hunyuan3d`), que exigem `accept_restricted_license: true` e emitem avisos explícitos de licença.
- **Política de remoção de fundo comercial:** permite apenas `birefnet-lite` (`MIT`), `rembg` (`MIT`) ou `none`, bloqueando `BRIA RMBG-2.0` (`CC BY-NC 4.0`).
- **Adaptador CLI isolado (`SubprocessNeuralAdapter`):** vincula automaticamente qualquer backend cuja variável `MESHMIND_*_CMD` esteja configurada (sem `shell=True`, com substituição literal de placeholders, timeout `MESHMIND_NEURAL_TIMEOUT` e hash `SHA-256`).
- **Proveniência ponta a ponta (`neural_generate_asset` → Blender → `.provenance.json`):** importação opcional direta para `.blend` (`blend_out`) gravando `source_kind: "neural"` com `backend`, `license` e `sha256`. No `asset_export`, fontes neurais `MIT` preenchem `license: "MIT"` e `upstream_generator` automaticamente, enquanto fontes restritas (`sf3d`, `hunyuan3d`) travam `commercial_safe: false`.
- **Pixel Match (`neural_pixel_match`):** projeção ortográfica *clean-room* no worker Blender 5.2 LTS com raycast de oclusão (`BVHTree`), recorte automático por silhueta alfa, dilatação de margem UV contra *mipmap bleed* e conexão ao `Base Color` do `Principled BSDF`.
- **Delighting de albedo (`delight_albedo` em `bake_pbr_maps`):** atenua sombras de cavidade já cobertas pelo canal `AO` e comprime picos especulares extremos no mapa `_BC.png`.
- **Prop Sheets (`neural_slice_prop_sheet`):** fatia imagens em grade em PNGs individuais e gera `prop_sheet_manifest.json`.
- **Validação perceptual e geométrica (`neural_perceptual_check` e `meshmind doctor`):** distância simétrica de Chamfer (`trimesh`/`scipy`), similaridade de imagem (`Pillow`/`numpy`) e detecção de backends instalados (`CLIP`, `LPIPS`).
- **Skills, subagentes e hooks atualizados:** roteamento híbrido em `meshmind-asset` e `meshmind-finish`, ferramenta `neural_perceptual_check` liberada para `asset-reviewer` e confirmação no hook `guard` antes de backends com licença restrita.

**Servidor MCP e Instalador Antigravity**

- **Notificações JSON-RPC 2.0:** `MeshMindMCPServer.handle_jsonrpc` não responde mais a mensagens sem `id` válido nem ao namespace `notifications/*` (como `notifications/roots/list_changed`), corrigindo o encerramento `invalid request` no cliente MCP em Go do Antigravity.
- **Plugin de workspace no Antigravity (`agy`):** o instalador agora gera e gerencia `.agents/plugins/meshmind/plugin.json` e `.agents/plugins/meshmind/mcp_config.json` automaticamente dentro do projeto.

## 0.3.0

Correções da Fase 1, encontradas rodando o pipeline em Blender 5.2.6 de verdade.

**Pipeline**

- **O Quality Gate não aprova mais o que não viu:** `.blend` inexistente é erro, cena vazia reprova (`MESH_MISSING`) e `metrics.checks_not_run` lista o que não foi conferido. O gate também compara o GLB com o `.blend`. Novos códigos: `GLTF_SCENE_MISMATCH`, `GLTF_TEXTURES_MISSING`, `UV_OUT_OF_BOUNDS`, `UV_COLLAPSED`, `TEXEL_DENSITY_LOW`, `TEXTURE_MISSING` e `TEXTURE_RESOLUTION`.
- **Normalizar não desmonta mais o conjunto:** `scope` escolhe entre `asset` (padrão), `parts` (cada peça com seu pivô) e `each` (o comportamento por peça). Malhas compartilhadas, comuns em GLB, funcionam.
- **Bake com metal e com todos os materiais:** cor base e metálico saem certos, e as texturas são ligadas ao material. Antes o GLB saía sem imagem.
- **Sculta com todas as peças** (`--scene`) e ferramenta nova `sculta_preview`, para aprovar a forma em segundos.
- **Ferramenta nova `mesh_join`** e `dimensions` em `mesh_create_primitive`.
- **LODs** com `_LOD0`, contados um por vez no orçamento, com o mesmo UV e material. O GLB leva só o LOD0.
- **Modificadores:** BOOLEAN aceita o outro objeto pelo nome; opção desconhecida é erro.
- **`gltf-validator` do npm roda de fato.** Peças com UV não são mais acusadas de soltas.
- **Peças que se movem:** `isolate` no bake e `object_names` para exportar, validar e ver uma peça só.
- **Malha que já tem textura** pode ganhar UV novo: a cor antiga é transferida no bake.
- **Shape keys** preservadas também no FBX, que não leva mais câmera nem luz.
- **Proveniência:** malha externa só é `commercial_safe` com `license_id`; versões do MeshMind e do Blender corretas.
- **Ferramenta nova `material_from_textures`:** aplica texturas de madeira, metal ou pedra no tamanho real, com o veio no sentido da peça, e o bake leva tudo para o atlas. A licença da textura vai para a proveniência.
- **Distância entre malhas** medida até a superfície. Antes, um arquivo comparado com ele mesmo podia reprovar (`GEO_HAUSDORFF_EXCEEDED`).
- **Prévias** com três luzes e uma folha com todas as vistas.

**Skills, subagentes, hooks e rules**

- Skills reescritas no padrão da Anthropic, em inglês, com resposta no idioma do usuário: dizem quando usar e quando não usar, e o detalhe fica em `references/`.
- **Uma skill por etapa, com um orquestrador e nomes novos.** Atualizar tira os nomes antigos e guarda o que você editou neles.

  | Antes | Agora |
  | :-- | :-- |
  | `blender-pipeline-games-pc` | `meshmind-asset` (conduz do pedido à entrega), `meshmind-shape` (forma) e `meshmind-finish` (malha pronta até o arquivo final) |
  | `unity-asset-export` | `meshmind-unity` |
  | `rigging-qa-blender` | `meshmind-rig-check` |

- **Guia [docs/skills.md](docs/skills.md)** de construção e validação de skills, com pedidos de teste de disparo em `tests/skill-evals/`.
- **Ficha do modelo:** antes de modelar, a skill pergunta onde o modelo vai ser usado, como deve ser, a textura de cada material e que peças são separadas. A ficha mostra em que etapa a construção está, guarda o histórico e permite retomar em outra conversa.
- **Texturas:** guia de sites grátis com a regra de cada um, script `fetch_texture.py` que baixa só CC0 do Poly Haven e do ambientCG, e exemplo de madeira e ferro procedurais com o MaterialCraft, do ArtCraft, em `examples/materialcraft/`. Nenhum usa IA.
- **Rodadas de aprovação:** a forma é mostrada ao usuário antes de UV e bake, e o material antes de exportar.
- **Construção e revisão por subagentes:** `asset-shaper` faz a forma, `asset-finisher` o acabamento e `asset-reviewer` confere sem ter feito. Eles respondem à `meshmind-asset` em um formato fixo, e só ela fala com o usuário.
- Hooks do Claude Code: perguntam antes de script solto no Blender e cobram o Quality Gate do que foi exportado.
- Só uma rule vai para o projeto do usuário, e só carrega com arquivo 3D. As de desenvolvimento ficam neste repositório.
- Unity: BlendShape de 0 a 100 é do FBX (0 a 1 no glTFast), LOD Group automático é do FBX, e a Mask Map vai em dois campos no URP. Script `orm_to_mask.py` faz a conversão.

**Instalador**

- Skill sua com o mesmo nome não é trocada; o que você editou é guardado também no `--remover`.
- Trocar de agente ou atualizar não deixa arquivo órfão. O `install.json` não consegue apontar para fora do projeto.
- Liga o servidor MCP por `uvx`, sem clone nem `.venv`. Não instala mais pacote global do npm sem pedir.
- `--conferir` confere os arquivos e sai com 1 se faltar algo. O download é conferido com `SHA256SUMS`.
- `install.ps1` sem BOM e sem parar em avisos do `uv`.

**Mudanças de comportamento:** `asset_validate` exige `blend_in` ou `scene_data`; `asset_normalize_transforms` trata a cena como um conjunto; `uv_unwrap_and_pack` recusa cena que já tem LODs; o bake troca os materiais da peça pelo assado (`link_textures: false` mantém os antigos); `cage_extrusion` passou de 5 cm fixos para 0,5% do tamanho da peça.

## 0.2.0

- **Skill `blender-pipeline-games-pc` revisada após teste real (`TestMesh`):**
  - **Passo 0 — Briefing obrigatório:** pergunta dimensões, estilo, materiais, detalhes funcionais, categoria e resolução quando o pedido for aberto.
  - **Sculta como *first-choice* para *hard-surface*:** instrução explícita via MCP (`sculta_prototype_to_blender`) ou CLI (`npx -y sculta-3d eval --strict --out base.glb script.sculta` + `--render`).
  - **Checagem real de ambiente:** inclui `/snap/bin/blender` e proíbe fallback silencioso para script Python 2D improvisado.
  - **Entrega visual obrigatória:** sempre exibir o render 3D real, tabela de métricas, `.blend` final (para `File > Open`) e `.glb` (com aviso para abrir via `File > Import > glTF 2.0`).
  - **Tabela de Import/Export do Blender 5.x:** `bpy.ops.import_scene.gltf`/`fbx` e `bpy.ops.wm.obj_import`/`stl_import`/`ply_import`/`usd_import`.

## 0.1.2

- **Correção no destino padrão do instalador:** `scripts/install_skills.py` agora usa o diretório atual (`cwd`) em vez do diretório temporário extraído da release (`/tmp/meshmind-install.*`), garantindo que `curl ... | sh` instale as skills e rules na pasta real do projeto.
- **Evita criar `.venv` descartável em `/tmp`:** ao rodar fora de um clone (`target != ROOT`), instala dependências globais aplicáveis (ex.: `gltf-validator` via npm) e orienta sobre `.venv` no clone local.
- **Detecção correta de opcionais e `gltf-validator`:** reconhece o pacote npm global `gltf-validator` (que não expõe binário CLI), `sculta` via fallback `npx -y sculta-3d` e distingue claramente `py:open3d` e `py:mcp` como `[OPCIONAL]`.

## 0.1.1

- **Instalação automática de dependências:** `scripts/install_skills.py` agora detecta e instala automaticamente dependências faltantes (`trimesh`, `numpy`, `scipy` e `gltf-validator` quando `npm` está disponível) via `scripts/setup_env.sh`, com flag `--sem-deps` para pular.
- **Correção no empacotamento da release:** `package.py` passou a incluir `src/` no `.tar.gz`/`.zip`, permitindo `uv pip install -e '.[qa,dev]'` na instalação de 1 linha sem clone.

## 0.1.0

- **Fase 1 concluída:** núcleo MCP (`stdio`), perfil `games_pc`, segurança (`0600` + `HMAC-SHA256`, `--disable-autoexec`, `blender_exec_python` *opt-in*) e `.provenance.json`.
- **Pipeline Blender 5.x headless:** reparo, retopologia, LODs, UV unwrap/pack, *bake* Cycles PBR/ORM (`ADJACENT_FACES`), preview 4 vistas (`lit`, `clay`, `normals`, `culling_magenta`) e exportação `GLB`/`FBX` com verificação *round-trip* e proteção para *Shape Keys*.
- **Quality Gate:** `bmesh`, `trimesh`/`scipy` (*floaters* e Hausdorff) e inspeção GLB / `gltf-validator`.
- **Integração opcional Sculta (`v0.6.0+`, MIT) → Blender:** `sculta_status` e `sculta_prototype_to_blender` com rastreamento `upstream_*` no `.provenance.json`.
- **Skills, Rules e Instalador:** 4 rules (`licensing-and-isolation`, `blender-5x-headless`, `games-pc-standards`, `error-analysis`), 3 skills (`blender-pipeline-games-pc`, `unity-asset-export`, `rigging-qa-blender`) e instaladores multi-agente (`install.sh` / `install.ps1`) com `package.py` e publicação via GitHub Releases.
