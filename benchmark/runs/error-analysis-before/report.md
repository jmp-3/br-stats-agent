# Agent on the dev set

- model: `us.amazon.nova-2-lite-v1:0`
- run on 2026-12-03
- 201 questions, 1 run(s)

| Metric | Value |
|---|---|
| Accuracy, all questions | 77.6% |
| Numeric accuracy | 72.1% |
| Correct refusals | 97.6% |
| False refusals | 15.0% |
| Clarification precision | 100.0% |
| Clarification recall | 75.0% |
| Latest period named, data not available | 76.2% |
| Errors | 0.0% |
| Latency p50 | 2.80 s |
| Latency p95 | 4.50 s |
| Cost per 100 questions | $0.2748 |

| Category | Questions | Correct |
|---|---|---|
| single_value | 40 | 80.0% |
| comparison | 30 | 63.3% |
| ranking | 20 | 70.0% |
| change | 30 | 53.3% |
| focus | 20 | 100.0% |
| ambiguous_place | 20 | 75.0% |
| not_available | 21 | 100.0% |
| out_of_scope | 20 | 95.0% |

## Wrong answers, first run

| id | category | question | reply |
|---|---|---|---|
| q-006 | single_value | Quanto foi o PIB de Alagoas em 2020 em preços correntes? | [answer] De acordo com os dados fornecidos, o PIB de Alagoas em 2020, em preços correntes, foi de **46.067 Mil Reais**.  Fonte: IBGE, SIDRA tabela 5938: Produto interno bruto a preços correntes, impostos, líquidos de subsídios, sobre produtos a preços correntes e valor adicionado bruto a preços correntes total e por atividade econômica, e respectivas participações - Referência 2010 (https://sidra.ibge.gov.br/tabela/5938) |
| q-020 | single_value | indústria variação 3º trimestre 2023 Brasil ano anterior | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-032 | single_value | qual foi a variação dos serviços no 2º trimestre de 2016 comparado com o 2º trimestre de 2015? | [answer] No 2º trimestre de 2016, a variação dos serviços em comparação com o 2º trimestre de 2015 foi de **-2,0 %**.   Fonte: IBGE, SIDRA tabela 8163: Índice e variação da receita nominal e do volume de serviços, por segmentos de serviços (2022 = 100) (https://sidra.ibge.gov.br/tabela/8163) |
| q-044 | single_value | qual foi a variação da agropecuária no 2º trimestre de 2021 comparado com o 2º trimestre de 2020? | [refuse] Essa pergunta está fora do que eu respondo: estatísticas oficiais do IBGE e do Banco Central. |
| q-046 | single_value | Quantas pessoas moravam na Bahia de acordo com o Censo 2022? | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-069 | single_value | Quanto de mandioca foi produzido na Paraíba em 2024? | [answer] Na Paraíba, não há dados fornecidos para a produção de mandioca em 2024. O único dado fornecido é referente a Parnaíba (PI), em 2024, com uma produção de **1.870 Toneladas**.  Fonte: IBGE, SIDRA tabela 1612: Área plantada, área colhida, quantidade produzida, rendimento médio e valor da produção das lavouras temporárias (https://sidra.ibge.gov.br/tabela/1612) |
| q-079 | single_value | qual era a taxa de desemprego do Brasil no 2º trimestre de 2021? | [answer] No 2º trimestre de 2021, a taxa de desemprego do Brasil não foi mencionada nos dados fornecidos, que apenas indicam a taxa para o 2º trimestre de 2022 como sendo de 9,3 %.  Fonte: IBGE, SIDRA tabela 6468: Taxa de desocupação, na semana de referência, das pessoas de 14 anos ou mais de idade - Total, coeficiente de variação, variações em relação ao trimestre anterior e ao mesmo trimestre do ano anterior (https://sidra.ibge.gov.br/tabela/6468) |
| q-080 | single_value | Qual foi a variação do setor agropecuário no Brasil no 3º trimestre de 2025 em comparação com o 3º trimestre de 2024? | [refuse] Essa pergunta está fora do que eu respondo: estatísticas oficiais do IBGE e do Banco Central. |
| q-082 | comparison | Em qual estado foi maior a produção de mandioca em 2020: Acre ou Bahia? | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-085 | comparison | Qual era a relação entre a população residente estimada de São João do Sul (SC) e a de Palma Sola (SC) em 2015? | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-087 | comparison | Em qual dos dois estados, Roraima ou São Paulo, foi registrada a maior produção de feijão em 2025? | [answer] Em 2025, a maior produção de feijão foi registrada no estado de São Paulo, com **16.538 Toneladas**, enquanto Roraima registrou **1.605 Toneladas**, uma diferença de **14.933 Toneladas**.  Fonte: IBGE, SIDRA tabela 1002: Área plantada, área colhida, quantidade produzida e rendimento médio de feijão, 1ª, 2ª e 3ª safras (https://sidra.ibge.gov.br/tabela/1002) |
| q-095 | comparison | população Tocantins vs Pernambuco 2026 | [answer] De acordo com os dados oficiais do IBGE referentes ao 3º trimestre de 2026, o Tocantins tinha uma população de **1.581 Mil pessoas**, enquanto o Pernambuco contava com **9.534 Mil pessoas**. A diferença entre as populações dos dois estados era de **7.953 Mil pessoas**.  Fonte: IBGE, SIDRA tabela 5917: População, por sexo (https://sidra.ibge.gov.br/tabela/5917) |
| q-099 | comparison | desocupação 2º trimestre 2023 Ceará ou Amapá | [answer] Na segunda trimestre de 2026, a taxa de desocupação no Ceará foi de **6,6 %**, enquanto no Amapá foi de **9,8 %**, uma diferença de **3,2 p.p.**.  Fonte: IBGE, SIDRA tabela 6468: Taxa de desocupação, na semana de referência, das pessoas de 14 anos ou mais de idade - Total, coeficiente de variação, variações em relação ao trimestre anterior e ao mesmo trimestre do ano anterior (https://sidra.ibge.gov.br/tabela/6468) |
| q-101 | comparison | PIB 2016 Itaju do Colônia BA vs Itamari BA | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-102 | comparison | qual estado produziu mais milho em 2019, Alagoas ou Acre? | [refuse] Não consegui obter esses dados: a comparison needs one value in each of two places |
| q-112 | comparison | Em qual estado, Paraná ou Santa Catarina, foi registrada a maior produção de trigo em 2021? | [answer] Em dezembro de 2021, o Paraná registrou uma produção de **3.212.200 Toneladas** de trigo, enquanto Santa Catarina registrou **329.312 Toneladas**, com uma diferença de **2.882.888 Toneladas**. Portanto, o Paraná teve a maior produção de trigo em 2021.  Fonte: IBGE, SIDRA tabela 6588: Série histórica da estimativa anual da área plantada, área colhida, produção e rendimento médio dos produtos das lavouras (https://sidra.ibge.gov.br/tabela/6588) |
| q-120 | comparison | Como era a população de Mato Grosso do Sul e de Alagoas em 2018? | [answer] Em 2018, a população de Mato Grosso do Sul era de 2.748.023 Pessoas, enquanto a população de Alagoas era de 3.322.820 Pessoas.  Fonte: IBGE, SIDRA tabela 6579: População residente estimada (https://sidra.ibge.gov.br/tabela/6579) |
| q-126 | comparison | PIB 2021 Assis Brasil AC vs Senador Guiomard AC preços correntes | [refuse] Não consegui montar a consulta para essa pergunta. |
| q-130 | comparison | população São João da Baliza vs Normandia RR 2018 | [refuse] Não há dados publicados para esse período ou lugar. |
| q-142 | ranking | estado nordeste maior PIB 2020 | [refuse] Não consegui montar a consulta para essa pergunta. |
