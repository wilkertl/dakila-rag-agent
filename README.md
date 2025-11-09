# Agente de Recuperação de Documentação - RAG Dakila-AI

## Visão Geral

Este agente foi projetado para responder perguntas relacionadas aos documentos da Biblioteca Dakila carregados no Vertex AI RAG Engine. Ele utiliza Geração Aumentada por Recuperação (RAG) com o Vertex AI RAG Engine para buscar trechos relevantes de documentação, que são então sintetizados por um LLM (Gemini) para fornecer respostas informativas com citações.

![RAG Architecture](RAG_architecture.png)

Este diagrama descreve o fluxo de trabalho do agente, projetado para fornecer respostas informadas e conscientes do contexto. As consultas do usuário são processadas pelo kit de desenvolvimento de agentes. O LLM determina se o conhecimento externo (corpus RAG) é necessário. Se sim, a ferramenta `VertexAiRagRetrieval` busca informações relevantes do corpus configurado no Vertex RAG Engine. O LLM então sintetiza essas informações recuperadas com seu conhecimento interno para gerar uma resposta precisa, incluindo citações apontando de volta para os documentos fonte.

## Detalhes do Agente

| Atributo              | Detalhes                                                                                                                                                                                            |
| :-------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tipo de Interação** | Conversacional                                                                                                                                                                                      |
| **Complexidade**      | Intermediário                                                                                                                                                                                       |
| **Tipo de Agente**    | Agente Único                                                                                                                                                                                        |
| **Componentes**       | Ferramentas, RAG, Avaliação, Sistema de Fallback                                                                                                                                                   |
| **Vertical**          | Horizontal                                                                                                                                                                                          |

### Arquitetura do Agente

![RAG](RAG_workflow.png)

### Principais Funcionalidades

#### 🔍 **Retrieval-Augmented Generation (RAG)**
- Utiliza o [Vertex AI RAG Engine](https://cloud.google.com/vertex-ai/generative-ai/docs/rag-overview) para buscar documentação relevante
- Corpus Dakila-AI com **365 documentos** incluindo:
  - 148 apostilas da Biblioteca Dakila
  - 217 informativos da Biblioteca Dakila
- Similarity top-k: 10 documentos mais relevantes
- Vector distance threshold: 0.6

#### 🔄 **Sistema de Fallback Automático de Modelos** (NOVO)
- Resiliência automática contra erros 429 (Too Many Requests) e congestionamento
- Cascata de modelos Gemini:
  1. `gemini-2.5-flash` (primário - mais rápido e recente)
  2. `gemini-2.5-flash-lite` (versão lite)
  3. `gemini-2.0-flash-001` (estável anterior)
  4. `gemini-1.5-flash` (backup final)
- Retry configurável: 2 tentativas por modelo
- Logs detalhados de todas as tentativas
- Documentação completa em [`MODEL_FALLBACK.md`](MODEL_FALLBACK.md)

#### 📦 **Importação de Documentos do Google Cloud Storage** (NOVO)
- Script `import_from_gcs.py` para importação em massa de documentos
- Suporta múltiplos formatos: PDF, TXT, HTML, MD, JSON, JSONL
- Importação em lotes de 25 arquivos (limite do Vertex AI)
- Gerenciamento automático de corpus (criação ou uso de existente)
- Chunking configurável: tamanho 512, overlap 100

#### 📚 **Suporte a Citações**
- Citações precisas para o conteúdo recuperado, formatadas como URLs
- Formato estruturado ao final das respostas
- Rastreamento de fontes múltiplas

#### 📝 **Instruções Claras**
- Segue diretrizes rigorosas para fornecer respostas factuais
- Sistema de citações apropriado
- Detecção de contexto conversacional vs. consultas específicas

#### 🧪 **Sistema de Avaliação**
- Framework de testes com `pytest`
- Testes de trajetória de ferramentas
- Testes de correspondência de respostas
- Dados de teste em JSON

#### 🚀 **Deploy em Produção**
- Suporte a Vertex AI Agent Engine
- Scripts de deploy automatizados
- Gerenciamento de permissões

## Configuração e Instruções de Instalação

### Pré-requisitos

- **Conta Google Cloud:** Você precisa de uma conta Google Cloud
- **Python 3.10+:** Certifique-se de ter Python 3.10 ou versão posterior instalada
- **uv:** Para gerenciamento de dependências. Siga as instruções no [site oficial do uv](https://docs.astral.sh/uv/)

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

- **Git:** Certifique-se de ter o git instalado

### Configuração do Projeto

1.  **Clone o Repositório:**

    ```bash
    git clone https://github.com/google/adk-samples.git
    cd adk-samples/python/agents/RAG
    ```

2.  **Instale as Dependências:**

    ```bash
    uv sync
    ```

    Este comando lê o arquivo `pyproject.toml` e instala todas as dependências necessárias em um ambiente virtual.

3.  **Configure as Variáveis de Ambiente:**

    Renomeie o arquivo `.env.example` para `.env` e configure as seguintes variáveis:

    ```bash
    # Escolha o Backend do Modelo: 0 -> ML Dev, 1 -> Vertex
    GOOGLE_GENAI_USE_VERTEXAI=1

    # Configuração do backend Vertex
    GOOGLE_CLOUD_PROJECT=seu-projeto-id
    GOOGLE_CLOUD_LOCATION=us-east1

    # Corpus existente no Vertex RAG Engine
    RAG_CORPUS='projects/SEU_PROJETO_NUMBER/locations/us-east1/ragCorpora/SEU_CORPUS_ID'

    # Nome do bucket de staging para deploy no Agent Engine
    STAGING_BUCKET=gs://seu-bucket-nome

    # ID do Agent Engine (atualizado automaticamente após deploy)
    AGENT_ENGINE_ID=YOUR_VALUE_HERE
    ```

4. **Configure o Corpus RAG:**

    Se você já tem um corpus existente no Vertex AI RAG Engine, configure a informação do corpus no seu arquivo `.env` conforme mostrado acima.

    Se ainda não tem um corpus configurado, veja a seção "Como Fazer Upload de Arquivos para o Corpus RAG".

## Como Fazer Upload de Arquivos para o Corpus RAG

### Método 1: Importação em Massa do Google Cloud Storage (Recomendado)

O script `rag/shared_libraries/import_from_gcs.py` permite importar múltiplos arquivos do GCS em lotes.

**Funcionalidades:**
- Importação em massa de arquivos do GCS
- Suporta: `.pdf`, `.txt`, `.html`, `.md`, `.json`, `.jsonl`
- Processamento em lotes de 25 arquivos
- Gerenciamento automático de corpus
- Configuração de chunking (tamanho: 512, overlap: 100)

**Como usar:**

1.  **Autentique-se com sua conta Google Cloud:**
    ```bash
    gcloud auth application-default login
    ```

2.  **Configure as variáveis de ambiente no `.env`:**
    ```bash
    GOOGLE_CLOUD_PROJECT=seu-projeto-id
    GOOGLE_CLOUD_LOCATION=us-east1
    ```

3.  **Execute a importação:**

    ```bash
    # Importar todos os arquivos de uma pasta GCS
    uv run python rag/shared_libraries/import_from_gcs.py --bucket seu-bucket --prefix pasta/no/gcs/

    # Exemplo: Importar apostilas da Biblioteca Dakila
    uv run python rag/shared_libraries/import_from_gcs.py \
        --bucket advanced-rag-system-corpus \
        --prefix apostilas-biblioteca-dakila/output-apostilas-txt/

    # Exemplo: Importar informativos da Biblioteca Dakila
    uv run python rag/shared_libraries/import_from_gcs.py \
        --bucket advanced-rag-system-corpus \
        --prefix informativos-biblioteca-dakila/output-informativos-txt/
    ```

4.  **Parâmetros opcionais:**

    ```bash
    # Especificar extensões de arquivo
    uv run python rag/shared_libraries/import_from_gcs.py \
        --bucket seu-bucket \
        --prefix sua-pasta/ \
        --extensions .pdf .txt .md

    # Ajuda e opções
    uv run python rag/shared_libraries/import_from_gcs.py --help
    ```

O script criará automaticamente um corpus (se necessário) e atualizará a variável `RAG_CORPUS` no seu arquivo `.env`.

### Método 2: Upload de Arquivo Único (Método Original)

Para fazer upload de um único arquivo PDF, use o script `rag/shared_libraries/prepare_corpus_and_data.py`.

**Comportamento padrão (upload do 10-K da Alphabet):**
```bash
uv run python rag/shared_libraries/prepare_corpus_and_data.py
```

**Para fazer upload de um PDF diferente de uma URL:**

1. Abra `rag/shared_libraries/prepare_corpus_and_data.py`
2. Modifique as seguintes variáveis:
   ```python
   CORPUS_DISPLAY_NAME = "Seu_Nome_Corpus"
   CORPUS_DESCRIPTION = "Descrição do seu corpus"
   PDF_URL = "https://caminho/para/seu/documento.pdf"
   PDF_FILENAME = "seu_documento.pdf"
   ```
3. Execute o script:
   ```bash
   uv run python rag/shared_libraries/prepare_corpus_and_data.py
   ```

**Para fazer upload de um arquivo PDF local:**

1. Modifique a função `main()` no script para usar `upload_pdf_to_corpus` diretamente
2. Execute o script

Mais detalhes sobre gerenciamento de dados no Vertex RAG Engine podem ser encontrados na [página de documentação oficial](https://cloud.google.com/vertex-ai/generative-ai/docs/rag-quickstart).

## Executando o Agente

Você pode executar o agente usando o comando ADK no seu terminal.

### Método 1: CLI Interativo

```bash
adk run rag
```

### Método 2: Interface Web do ADK

```bash
adk web
```

Selecione o RAG no menu dropdown.

### Método 3: Teste Direto (sem ADK)

```bash
# Teste básico com GenerativeModel
uv run python test_direct.py

# Teste com sistema de fallback
uv run python test_fallback.py

# Teste de simulação (sem usar quota da API)
uv run python test_fallback_simulation.py
```

### Exemplo de Interação

**Exemplo 1: Recuperação de Informação sobre Ratanabá**

**Usuário:** O que é Ratanabá?

**Agente:** Ratanabá é uma antiga cidade descrita nos conhecimentos da Biblioteca Dakila, relacionada à história da humanidade e às civilizações ancestrais. [Informação baseada no corpus carregado com detalhes específicos dos documentos]

**Citações:**
1) Apostila História da Humanidade - Fevereiro 2017
2) Informativo Ratanabá - Março 2024

**Exemplo 2: Informação sobre Obeliscos Quânticos**

**Usuário:** O que são os obeliscos quânticos?

**Agente:** [Resposta baseada no documento específico sobre obeliscos quânticos do corpus]

**Citações:**
1) Obeliscos Quânticos - Fevereiro 2025

## Sistema de Fallback de Modelos

O agente possui um sistema automático de fallback para lidar com congestionamento e rate limiting (erro 429).

### Como Funciona

Quando um modelo encontra erro 429, o sistema automaticamente:
1. Tenta novamente com o mesmo modelo (até 2 vezes)
2. Se falhar, passa para o próximo modelo na cascata
3. Continua até encontrar um modelo disponível
4. Registra todos os eventos em logs detalhados

### Ordem de Fallback

```
gemini-2.5-flash (primário)
    ↓ (erro 429)
gemini-2.5-flash-lite
    ↓ (erro 429)
gemini-2.0-flash-001
    ↓ (erro 429)
gemini-1.5-flash (backup final)
```

### Configuração Customizada

```python
from rag.model_fallback import ModelFallbackManager

# Personalizar modelos e comportamento
manager = ModelFallbackManager(
    models=['gemini-2.5-flash', 'gemini-1.5-flash'],
    retry_delay=2.0,  # segundos entre tentativas
    max_retries_per_model=3,  # tentativas por modelo
)
```

### Documentação Completa

Para informações detalhadas sobre o sistema de fallback, consulte:
- **[MODEL_FALLBACK.md](MODEL_FALLBACK.md)** - Documentação completa
- **[README_FALLBACK.md](README_FALLBACK.md)** - Guia de implementação

### Testes de Fallback

```bash
# Teste de simulação (sem usar API quota)
uv run python test_fallback_simulation.py

# Teste com API real
uv run python test_fallback.py
```

## Avaliando o Agente

O sistema possui dois métodos de avaliação complementares.

### Método 1: Avaliação com ADK (Padrão)

A avaliação pode ser executada do diretório `RAG` usando o módulo `pytest`:

```bash
uv sync --dev
uv run pytest eval
```

**Framework de avaliação ADK:**

1. **test_eval.py**: Script principal que orquestra o processo de avaliação usando o `AgentEvaluator` do Google ADK

2. **conversation.test.json**: Contém sequências de casos de teste estruturados como conversação, incluindo:
   - Consultas do usuário
   - Uso esperado de ferramentas
   - Respostas de referência

3. **test_config.json**: Define critérios e limites de avaliação:
   - `tool_trajectory_avg_score`: Mede o uso apropriado das ferramentas
   - `response_match_score`: Mede a proximidade das respostas com as referências

### Método 2: Avaliação com RAGAS (Recomendado para Dakila-AI)

Integração com o framework RAGAS (Retrieval Augmented Generation Assessment) para avaliação avançada.

**Instalação:**

```bash
# Instalar dependências de avaliação
uv sync --dev
```

**Uso Básico:**

```bash
# Avaliar usando dataset padrão Dakila-AI
uv run python eval/evaluator_integration.py

# Avaliar com dataset customizado
uv run python eval/evaluator_integration.py \
    --input eval/data/meu_dataset.csv \
    --output eval/data/meus_resultados.csv \
    --threads 4 \
    --metrics factual_correctness answer_relevancy
```

**Métricas RAGAS Disponíveis:**

- **factual_correctness**: Verifica correção factual das respostas (0.0-1.0)
- **answer_relevancy**: Mede relevância da resposta para a pergunta (0.0-1.0)
- **context_recall**: Avalia completude do contexto recuperado (0.0-1.0)
- **context_precision**: Mede precisão dos documentos recuperados (0.0-1.0)

**Dataset de Exemplo:**

Incluído em `eval/data/dakila_qa_dataset.csv` com 20 perguntas sobre:
- Conceitos Dakila (Ratanabá, Urandir, Obeliscos Quânticos)
- Documentos da biblioteca
- Temas específicos (Energias Vibracionais, AQUADAKILA, etc.)

**Formato do CSV:**

```csv
user_input,reference
"O que é Ratanabá?","Ratanabá é uma antiga cidade..."
"Quem é Urandir?","Urandir Fernandes de Oliveira..."
```

**Documentação Completa:**

Para guia detalhado sobre o RAGAS evaluator, consulte: **[EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md)**

**Vantagens do RAGAS:**
- ✅ Métricas específicas para RAG
- ✅ Avaliação de correção factual
- ✅ Medição de relevância
- ✅ Análise de contexto recuperado
- ✅ Processamento paralelo
- ✅ Integração direta com agente ADK

## Fazendo Deploy do Agente

O agente pode ser implantado no Vertex AI Agent Engine usando os seguintes comandos:

```bash
uv run python deployment/deploy.py
```

Após fazer deploy do agente, você verá a seguinte mensagem de log INFO:

```
Deployed agent to Vertex AI Agent Engine successfully, resource name: projects/<PROJECT_NUMBER>/locations/us-central1/reasoningEngines/<AGENT_ENGINE_ID>
```

Anote o resource name do Agent Engine e atualize o arquivo `.env` de acordo, pois isso é crucial para testar o agente remoto.

## Testando o Agente Implantado

Após fazer deploy do agente, siga estes passos para testá-lo:

1. **Atualize as Variáveis de Ambiente:**
   - O `AGENT_ENGINE_ID` deve ter sido atualizado automaticamente pelo script `deployment/deploy.py`
   - Verifique se está configurado corretamente no `.env`

2. **Conceda Permissões de Acesso ao Corpus RAG:**
   ```bash
   chmod +x deployment/grant_permissions.sh
   ./deployment/grant_permissions.sh
   ```

3. **Teste o Agente Remoto:**
   ```bash
   uv run python deployment/run.py
   ```

### Alternativa: Usando Agent Starter Pack

Você também pode usar o [Agent Starter Pack](https://goo.gle/agent-starter-pack) para criar uma versão pronta para produção deste agente:

```bash
# Criar e ativar ambiente virtual
python -m venv .venv && source .venv/bin/activate

# Instalar o starter pack e criar seu projeto
pip install --upgrade agent-starter-pack
agent-starter-pack create my-rag-agent -a adk@rag
```

**Alternativa usando uv:**
```bash
uvx agent-starter-pack create my-rag-agent -a adk@rag
```

## Customização

### Personalizar o Agente

Você pode customizar a instrução do sistema para o agente e adicionar mais ferramentas conforme sua necessidade. Edite o arquivo `rag/prompts.py` para modificar as instruções.

**Arquivo de instruções:** `rag/prompts.py`

### Personalizar o Vertex RAG Engine

Você pode ler mais sobre a [documentação oficial do Vertex RAG Engine](https://cloud.google.com/vertex-ai/generative-ai/docs/rag-quickstart) para mais detalhes sobre customização de corpora e dados.

**Configurações disponíveis:**
- Similarity top-k (padrão: 10)
- Vector distance threshold (padrão: 0.6)
- Chunk size (padrão: 512)
- Chunk overlap (padrão: 100)

### Integrar Outras Fontes de Recuperação

Você também pode integrar suas fontes de recuperação preferidas para aprimorar as capacidades do agente. Por exemplo, você pode facilmente substituir ou aumentar a ferramenta `VertexAiRagRetrieval` existente com uma ferramenta que utiliza Vertex AI Search ou qualquer outro mecanismo de recuperação.

## Corpus Dakila-AI

### Estatísticas do Corpus Atual

- **Total de Documentos:** 365
- **Apostilas:** 148 documentos
- **Informativos:** 217 documentos
- **Localização:** Google Cloud Storage bucket `advanced-rag-system-corpus`
- **Região:** us-east1
- **Modelo de Embedding:** text-embedding-004

### Conteúdo

O corpus inclui:

**Apostilas da Biblioteca Dakila:**
- Apostilas mensais desde 2000 até 2025
- Apostilas de cursos introdutórios (I, II, III)
- Apostilas sobre temas específicos:
  - A Lua
  - Exercícios de Energias Vibracionais
  - História da Humanidade
  - Técnicas de Palestras
  - Habilidades
  - Namoro
  - Tempo e Espaço
  - E muito mais...

**Informativos da Biblioteca Dakila:**
- Informativos mensais de 2024-2025
- Temas especiais:
  - Obeliscos Quânticos
  - Treinamento de Pesquisadores
  - Os 4 Grupos
  - Anomalia do Atlântico Sul
  - Eclipse Solar Total
  - Quem é Bil
  - AQUADAKILA
  - Ratanabá
  - Santo Graal
  - E muito mais...

### Gerenciamento do Corpus

**Adicionar mais documentos:**
```bash
uv run python rag/shared_libraries/import_from_gcs.py \
    --bucket advanced-rag-system-corpus \
    --prefix sua-nova-pasta/
```

**Listar arquivos no corpus:**
```python
from vertexai.preview import rag
import os

corpus_name = os.environ.get('RAG_CORPUS')
files = list(rag.list_files(corpus_name=corpus_name))
print(f"Total de arquivos: {len(files)}")
```

## Estrutura do Projeto

```
RAG/
├── rag/
│   ├── agent.py              # Agente principal com fallback
│   ├── prompts.py            # Instruções do sistema
│   ├── model_fallback.py     # Sistema de fallback de modelos
│   └── shared_libraries/
│       └── import_from_gcs.py # Script de importação GCS
├── eval/
│   ├── test_eval.py          # Testes de avaliação
│   └── data/
│       ├── conversation.test.json
│       └── test_config.json
├── deployment/
│   ├── deploy.py             # Script de deploy
│   ├── run.py                # Teste do agente remoto
│   └── grant_permissions.sh  # Script de permissões
├── tests/                    # Testes unitários
├── test_direct.py            # Teste direto sem ADK
├── test_fallback.py          # Teste do sistema de fallback
├── test_fallback_simulation.py # Simulação de fallback
├── .env                      # Variáveis de ambiente
├── pyproject.toml            # Configuração do projeto
├── README.md                 # Este arquivo
├── MODEL_FALLBACK.md         # Documentação do fallback
└── README_FALLBACK.md        # Guia de implementação
```

## Solução de Problemas

### Erros de Quota Excedida

Ao executar os scripts de preparação ou importação, você pode encontrar erros relacionados a quotas de API:

```
Error: 429 Quota exceeded for aiplatform.googleapis.com/online_prediction_requests_per_base_model
```

**Solução:**

1. Navegue até a página de **Quotas** no Google Cloud Console: [https://console.cloud.google.com/iam-admin/quotas](https://console.cloud.google.com/iam-admin/quotas)
2. Solicite aumento de quota seguindo a [documentação oficial](https://cloud.google.com/vertex-ai/docs/quotas#request_a_quota_increase)
3. Aguarde aprovação (geralmente 24-48 horas)

### Sistema de Fallback Ativando com Frequência

Se o sistema de fallback está sendo acionado frequentemente:

**Causas possíveis:**
- Quota baixa nos modelos primários
- Alto volume de requisições
- Horários de pico

**Soluções:**
1. Solicite aumento de quota para os modelos primários
2. Ajuste o `retry_delay` para aguardar mais tempo entre tentativas
3. Implemente rate limiting na sua aplicação
4. Monitore os logs para identificar padrões

### Erro de Permissões no GCS

```
Error: 403 Permission denied on bucket
```

**Solução:**

O script agora automaticamente concede permissões necessárias. Se ainda assim houver problemas:

```bash
# Conceder permissões manualmente
gcloud storage buckets add-iam-policy-binding gs://seu-bucket \
    --member="serviceAccount:service-SEU_PROJECT_NUMBER@gcp-sa-aiplatform.iam.gserviceaccount.com" \
    --role="roles/storage.objectViewer"
```

### Corpus Vazio ou Sem Documentos

Se o agente responde que não tem informações:

1. Verifique se o `RAG_CORPUS` está configurado no `.env`
2. Liste os arquivos no corpus:
   ```bash
   uv run python -c "from vertexai.preview import rag; import os; from dotenv import load_dotenv; load_dotenv(); files = list(rag.list_files(corpus_name=os.environ.get('RAG_CORPUS'))); print(f'Total: {len(files)} arquivos')"
   ```
3. Se vazio, execute a importação de documentos novamente

### Importação Lenta

A importação de grandes quantidades de documentos pode ser lenta devido a:
- Limite de 25 arquivos por lote (restrição do Vertex AI)
- Processamento de embeddings
- Rate limits da API

**Otimizações:**
- Execute a importação em horários de baixo tráfego
- Divida em múltiplas execuções se necessário
- Monitore os logs para identificar gargalos

## Recursos Adicionais

### Documentação

- [Vertex AI RAG Engine](https://cloud.google.com/vertex-ai/generative-ai/docs/rag-overview)
- [Google ADK](https://cloud.google.com/vertex-ai/generative-ai/docs/adk)
- [Gemini API](https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/gemini)

### Exemplos de Código

- **test_direct.py** - Uso direto do GenerativeModel
- **test_fallback.py** - Teste do sistema de fallback com API real
- **test_fallback_simulation.py** - Simulação de cenários de fallback

### Suporte

Para problemas ou dúvidas:
1. Verifique os logs do sistema (nível INFO)
2. Consulte a documentação específica (MODEL_FALLBACK.md para fallback)
3. Verifique o Console do Google Cloud para status de quotas

## Melhorias Futuras

Possíveis melhorias planejadas:

- [ ] Interface web customizada para Biblioteca Dakila
- [ ] Suporte a busca multimodal (imagens)
- [ ] Cache de respostas frequentes
- [ ] Analytics de uso do agente
- [ ] Integração com outros sistemas Dakila
- [ ] Suporte a múltiplos idiomas
- [ ] Sistema de feedback dos usuários

## Aviso Legal

Este exemplo de agente é fornecido apenas para fins ilustrativos e não se destina ao uso em produção. Serve como um exemplo básico de agente e um ponto de partida fundamental para indivíduos ou equipes desenvolverem seus próprios agentes.

Este exemplo não foi rigorosamente testado, pode conter bugs ou limitações, e não inclui recursos ou otimizações tipicamente necessários para um ambiente de produção (por exemplo, tratamento robusto de erros, medidas de segurança, escalabilidade, considerações de desempenho, logging abrangente ou opções avançadas de configuração).

Os usuários são os únicos responsáveis por qualquer desenvolvimento adicional, teste, endurecimento de segurança e implantação de agentes baseados neste exemplo. Recomendamos revisão completa, testes e implementação de salvaguardas apropriadas antes de usar qualquer agente derivado em um sistema ativo ou crítico.

## Licença

Copyright 2025 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
