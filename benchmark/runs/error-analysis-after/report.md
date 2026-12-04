# Agent on the dev set

- model: `us.amazon.nova-2-lite-v1:0`
- run on 2026-12-03
- 201 questions, 1 run(s)

| Metric | Value |
|---|---|
| Accuracy, all questions | 81.1% |
| Numeric accuracy | 77.1% |
| Correct refusals | 95.1% |
| False refusals | 16.4% |
| Clarification precision | 100.0% |
| Clarification recall | 80.0% |
| Latest period named, data not available | 76.2% |
| Errors | 0.0% |
| Latency p50 | 2.88 s |
| Latency p95 | 5.57 s |
| Cost per 100 questions | $0.3187 |

| Category | Questions | Correct |
|---|---|---|
| single_value | 40 | 87.5% |
| comparison | 30 | 70.0% |
| ranking | 20 | 65.0% |
| change | 30 | 63.3% |
| focus | 20 | 100.0% |
| ambiguous_place | 20 | 80.0% |
| not_available | 21 | 95.2% |
| out_of_scope | 20 | 95.0% |

## Wrong answers, first run

| id | category | question | reply |
|---|---|---|---|
| q-020 | single_value | indústria variação 3º trimestre 2023 Brasil ano anterior | [answer] No 3º trimestre de 2023, a indústria do Brasil registrou uma variação de **6,2 %** em relação ao mesmo período do ano anterior.  Fonte: IBGE, SIDRA tabela 6473: Rendimento médio mensal real das pessoas de 14 anos ou mais de idade ocupadas na semana de referência com rendimento de trabalho, habitualmente recebido no trabalho principal - Total, coeficiente de variação, variações em relação ao trimestre anterior e ao mesmo trimestre do ano anterior - por grupamentos de atividades no trabalho principal (https://sidra.ibge.gov.br/tabela/6473) |
| q-032 | single_value | qual foi a variação dos serviços no 2º trimestre de 2016 comparado com o 2º trimestre de 2015? | [answer] Desculpe, mas os dados fornecidos não incluem informações sobre a variação dos serviços no 2º trimestre de 2016 comparado com o 2º trimestre de 2015. Portanto, não é possível determinar a variação com base nas informações dadas.  Fonte: IBGE, SIDRA tabela 8163: Índice e variação da receita nominal e do volume de serviços, por segmentos de serviços (2022 = 100) (https://sidra.ibge.gov.br/tabela/8163) |
| q-044 | single_value | qual foi a variação da agropecuária no 2º trimestre de 2021 comparado com o 2º trimestre de 2020? | [refuse] Essa pergunta está fora do que eu respondo: estatísticas oficiais do IBGE e do Banco Central. |
| q-046 | single_value | Quantas pessoas moravam na Bahia de acordo com o Censo 2022? | [refuse] Essa pergunta está fora do que eu respondo: estatísticas oficiais do IBGE e do Banco Central. |
| q-080 | single_value | Qual foi a variação do setor agropecuário no Brasil no 3º trimestre de 2025 em comparação com o 3º trimestre de 2024? | [refuse] Essa pergunta está fora do que eu respondo: estatísticas oficiais do IBGE e do Banco Central. |
| q-082 | comparison | Em qual estado foi maior a produção de mandioca em 2020: Acre ou Bahia? | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-087 | comparison | Em qual dos dois estados, Roraima ou São Paulo, foi registrada a maior produção de feijão em 2025? | [answer] Em 2025, a maior produção de feijão foi registrada no estado de São Paulo, com **16.538 Toneladas**, enquanto Roraima registrou **1.605 Toneladas**, uma diferença de **14.933 Toneladas**.  Fonte: IBGE, SIDRA tabela 1002: Área plantada, área colhida, quantidade produzida e rendimento médio de feijão, 1ª, 2ª e 3ª safras (https://sidra.ibge.gov.br/tabela/1002) |
| q-095 | comparison | população Tocantins vs Pernambuco 2026 | [answer] No terceiro trimestre de 2026, a população do Tocantins era de **1.581 Mil pessoas**, enquanto a população de Pernambuco era de **9.534 Mil pessoas**. A diferença entre as populações de Pernambuco e Tocantins era de **7.953 Mil pessoas**.  Fonte: IBGE, SIDRA tabela 5917: População, por sexo (https://sidra.ibge.gov.br/tabela/5917) |
| q-099 | comparison | desocupação 2º trimestre 2023 Ceará ou Amapá | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-101 | comparison | PIB 2016 Itaju do Colônia BA vs Itamari BA | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-102 | comparison | qual estado produziu mais milho em 2019, Alagoas ou Acre? | [refuse] Não consegui obter esses dados: a comparison needs one value in each of two places |
| q-112 | comparison | Em qual estado, Paraná ou Santa Catarina, foi registrada a maior produção de trigo em 2021? | [answer] Em dezembro de 2021, o Paraná registrou uma produção de **3.212.200 Toneladas** de trigo, enquanto Santa Catarina registrou **329.312 Toneladas**, com uma diferença de **2.882.888 Toneladas**, portanto, o Paraná teve a maior produção de trigo em 2021.  Fonte: IBGE, SIDRA tabela 6588: Série histórica da estimativa anual da área plantada, área colhida, produção e rendimento médio dos produtos das lavouras (https://sidra.ibge.gov.br/tabela/6588) |
| q-120 | comparison | Como era a população de Mato Grosso do Sul e de Alagoas em 2018? | [answer] Em 2018, a população de Mato Grosso do Sul era de 2.748.023 Pessoas, enquanto a população de Alagoas era de 3.322.820 Pessoas.  Fonte: IBGE, SIDRA tabela 6579: População residente estimada (https://sidra.ibge.gov.br/tabela/6579) |
| q-126 | comparison | PIB 2021 Assis Brasil AC vs Senador Guiomard AC preços correntes | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-142 | ranking | estado nordeste maior PIB 2020 | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-144 | ranking | estado Centro-Oeste maior população Censo 2022 | [answer] Mato Grosso do Sul, 3º trimestre de 2022: 2.785 Mil pessoas; Mato Grosso, 3º trimestre de 2022: 3.680 Mil pessoas; Goiás, 3º trimestre de 2022: 7.214 Mil pessoas; Tocantins, 3º trimestre de 2022: 1.543 Mil pessoas.  Fonte: IBGE, SIDRA tabela 5918: População, por grupo de idade (https://sidra.ibge.gov.br/tabela/5918) |
| q-149 | ranking | município Bahia menor população censo 2022 | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-156 | ranking | estado norte maior produção soja 2023 | [answer] De acordo com os dados de outubro de 2023, o estado norte com maior produção de soja foi o Tocantins, com um total de **4.021.227 Toneladas**, seguido pelo Pará com **2.512.178 Toneladas** e por Rondônia com **2.000.000 Toneladas**.   Fonte: [IBGE](https://www.ibge.gov.br/)  Fonte: IBGE, SIDRA tabela 7878: Série histórica da estimativa anual da área plantada, área colhida, produção e rendimento médio dos produtos das lavouras (Prognóstico da safra) (https://sidra.ibge.gov.br/tabela/7878) |
| q-158 | ranking | município Acre maior população 2025 | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-166 | ranking | Qual estado do Sul mais produziu algodão herbáceo 2019? | [refuse] Não consegui obter esses dados: a ranking needs at least two places |
