# Como construir e validar uma skill do MeshMind

[Voltar ao README](../README.md)

Uma skill está pronta quando passa em quatro validações: arquivos, disparo, uso e asset final. O CI cobre a primeira e as ferramentas usadas na última. O disparo e o uso dependem de rodar a skill com pedidos reais, e alguém precisa olhar o asset.

O guia vale para skill nova, mudança em uma existente e divisão de uma skill em partes, dentro da Fase 1.

## As skills de hoje

| Skill | Papel | Pedido típico |
| :-- | :-- | :-- |
| `meshmind-asset` | Orquestrador: pedido, ordem das etapas, aprovações e entrega | "Crie uma mesa para o meu jogo" |
| `meshmind-shape` | Forma no Sculta, em rodadas | "Quero só ver a forma da porta" |
| `meshmind-finish` | Malha pronta até o arquivo final | "Conserte este GLB e faça os LODs" |
| `meshmind-character` | Personagens, roupas, pelo, esqueleto, clipes e partes que se movem | "Quantos triângulos uma raposa vestida deve ter?" |
| `meshmind-unity` | Asset pronto dentro da Unity | "O modelo chegou deitado na Unity" |
| `meshmind-rig-check` | Achar por que um rig deforma mal | "O joelho dobra para o lado errado" |

## Construção

### 1. Definir o trabalho

Responda antes de escrever. Se uma resposta não couber em uma frase, o escopo ainda está aberto.

- O que o usuário recebe no fim?
- Que frases ele diria para pedir isso?
- Que pedidos parecidos pertencem a outra skill?
- Que ferramentas do MCP ela usa? Se faltar uma, crie a ferramenta primeiro.

### 2. Decidir se divide

Separe em duas skills só quando cada parte for pedida sozinha. Tamanho não basta: texto longo vai para `references/`. UV, bake e LODs ficam juntos, porque refazer um obriga a refazer os outros.

O orquestrador não repete as instruções das etapas: ele manda carregar a skill de cada uma. As aprovações ficam nele, porque um subagente não conversa com o usuário no meio do trabalho.

### Como os agentes se comunicam

- **A ficha do modelo é a memória comum.** Cada subagente começa sem ver a conversa, então tudo o que ele precisa está na ficha.
- **Só o orquestrador escreve na ficha.** Os outros devolvem um bloco fixo: `STATUS`, arquivos, o que decidiram sozinhos e perguntas.
- **Quem constrói não julga.** O `asset-reviewer` recebe as imagens e a ficha, sem a opinião de quem fez.
- **Um construtor por asset**, porque dois gravariam no mesmo `.blend`. Assets diferentes podem ir em paralelo.

Subagente novo segue o mesmo bloco de resposta e diz o que devolve quando falta informação.

### 3. Montar a pasta

```text
.agents/skills/meshmind-finish/
├── SKILL.md        passos que valem para todo pedido
├── references/     detalhes, lidos só quando o passo manda
└── scripts/        contas e conversões que não podem variar
```

O nome começa com `meshmind-` e diz a etapa, não a ferramenta. Todo arquivo da pasta precisa ser citado no texto da skill, e uma skill não aponta para arquivo de outra. Os pedidos de teste ficam em `tests/skill-evals/`.

### 4. Escrever a descrição

É por ela que o agente decide se usa a skill. São três partes, nesta ordem:

1. O que a skill entrega.
2. `Use when`: os pedidos e os sintomas, com as palavras do usuário.
3. `Not for`: os pedidos vizinhos, com o nome da skill certa entre parênteses.

```text
Repairs, unwraps, bakes, adds LODs to, validates and exports an existing
game mesh. Use when the user has a .blend, .glb or .fbx and asks to fix,
texture, reduce or re-export it. Not for creating a new object
(meshmind-asset) or Unity import settings (meshmind-unity).
```

### Pesquisa dentro da skill

A pesquisa fica em `references/`, um assunto por arquivo, para o agente ler só o que precisa. Cada afirmação diz de onde vem: `[source]` (lida em fonte primária), `[measured]` (medida por nós), `[practice]` (costume da área), `[proposal]` (sugestão nossa) ou `[untested]` (ninguém rodou ainda).

- Um número da pesquisa é ponto de partida da conversa. Só vira limite quando o usuário concorda.
- O que um arquivo prova vira ferramenta e hook. O que depende de olhar continua como pergunta, e a entrega diz que não foi conferido.
- Os links e as licenças ficam em um arquivo só, com o mês da leitura.

### 5. Escrever as instruções

- Em inglês, mandando responder no idioma do usuário.
- Comece pelo resultado esperado.
- Explique o motivo da regra. "Os LODs vêm por último porque copiam o UV" funciona melhor que "SEMPRE faça os LODs por último".
- Chame as ferramentas pelo nome completo, como `meshmind:asset_validate`.
- Diga o que fazer quando faltar o Blender ou o servidor MCP.
- Marque onde parar e esperar o usuário: na ficha do modelo, depois da forma e antes de exportar.
- Exija que a entrega diga o que **não** foi conferido.
- Se os testes mostrarem o agente reescrevendo a mesma conta, transforme-a em script.

## Validação

Faça as quatro na ordem, da mais barata para a mais cara. Depois de uma correção, volte à primeira. Os limites de disparo e de uso são um ponto de partida.

| Validação | Passa quando | Se falhar, mexa em |
| :-- | :-- | :-- |
| 1. Arquivos | Todos os testes passam | Texto, nomes ou pastas |
| 2. Disparo | 90% dos pedidos vão para a skill certa | Descrição |
| 3. Uso | A versão nova supera a anterior e não cria erro novo | Instruções e referências |
| 4. Asset | Quality Gate aprovado e imagens aceitas por quem não fez o asset | Instruções ou ferramenta do MCP |

### 1. Arquivos

```bash
python -m unittest tests.test_skills tests.test_installer -v
```

Confere cabeçalho e tamanho da descrição, arquivos citados e esquecidos, nomes de skills, ferramentas e campos do MCP, e os limites do perfil.

**Mudou o nome de uma skill?** Atualize também o `asset-finisher`, as rules `3d-assets.md` e `characters.md`, o README e os testes. Acrescente o nome antigo ao teste `test_update_takes_out_the_old_skill_names`: quem atualiza não pode ficar com as duas, nem perder o que editou.

### 2. Disparo

```bash
python tests/skill-evals/run_triggers.py            # pedidos de ajuste, 3 vezes cada
python tests/skill-evals/run_triggers.py --holdout  # só na conferência final
```

O comando usa o Claude Code com a sua conta e gasta tokens, por isso não roda no CI. Ele abre cada pedido em uma sessão limpa, com todas as skills instaladas.

1. Acrescente a `tests/skill-evals/triggers.json` pelo menos 4 pedidos da skill nova e 2 parecidos que não são dela. Escreva como um usuário escreve, com gíria e erro de digitação.
2. Marque cerca de um terço com `"holdout": true`. Eles não servem para ajustar a descrição.
3. Rode, corrija a descrição e repita.

Os pedidos parecidos são os que mais ensinam: "reduz esse glb" é da `meshmind-finish`, e "quero imprimir em 3D" não é de nenhuma.

### 3. Uso

1. Escolha 3 pedidos: um simples, um com peça móvel e um com malha externa defeituosa.
2. Rode cada um em dois agentes separados: com a versão nova e com a anterior. Se a skill for nova, compare com o agente sem skill.
3. Não ajude o agente. Se ele travar, isso é um defeito da skill.
4. Leia o caminho, não só o resultado: passo pulado, ferramenta chamada errado, pergunta desnecessária, parada esquecida.
5. Corrija a causa geral, não o caso do teste.

Confira em cada rodada:

- mostrou a forma e esperou a aprovação;
- perguntou uso, aparência, textura e separação quando faltavam, em uma mensagem só;
- não mudou a categoria nem um limite só para ser aprovado;
- informou o que não conferiu.

### 4. Asset

1. Rode os testes com o Blender: `BLENDER_BIN=tests/blender_shim.sh python -m unittest tests.test_pipeline`. O pacote necessário está em [installation.md](installation.md#ambiente-de-quem-desenvolve-o-meshmind).
2. Valide o arquivo com `meshmind:asset_validate` e leia `checks_not_run`.
3. Peça a revisão do `asset-reviewer` só com as imagens e o pedido, sem contar o que esperar.
4. Mostre as imagens ao usuário. A aprovação dele vale mais que a do revisor.
5. Abra o asset na engine. Sem isso, escreva "não testado na Unity".

Corrigiu um defeito de ferramenta? Acrescente um teste que falhava antes da correção.

## Conferência antes da PR

- [ ] O trabalho da skill cabe em uma frase
- [ ] Os testes de arquivos e do instalador passaram
- [ ] O disparo foi medido com todas as skills instaladas
- [ ] A versão nova foi comparada com a anterior em 3 pedidos
- [ ] Um asset foi feito do início ao fim e aprovado no Quality Gate
- [ ] Uma pessoa olhou as imagens
- [ ] README e `CHANGELOG.md` estão atualizados
- [ ] A PR diz o que mudou para o usuário e o que não foi testado
