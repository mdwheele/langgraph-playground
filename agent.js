const dotenv = require("dotenv")
const { AIMessage, HumanMessage, SystemMessage } = require("@langchain/core/messages")
const { tool } = require("@langchain/core/tools")
const { ChatOpenAICompletions } = require("@langchain/openai")
const { END, START, MessagesAnnotation, StateGraph } = require("@langchain/langgraph")
const { ToolNode, toolsCondition } = require("@langchain/langgraph/prebuilt")
const { z } = require("zod")

dotenv.config({ quiet: true })

function getAgentConfig() {
  const providerName = process.env.PROVIDER_NAME
  const apiKey = process.env.API_KEY
  const model = process.env.MODEL
  const baseURL = process.env.BASE_URL
  
  if (!apiKey) {
    throw new Error(
      "Set API_KEY before running the agent.",
    )
  }

  if (!baseURL) {
    throw new Error(
      "Set BASE_URL before running the agent.",
    )
  }

  return {
    apiKey,
    model,
    baseURL,
    providerName
  }
}

function createModel() {
  const config = getAgentConfig()

  // Nutanix Enterprise AI accepted raw chat.completions requests in testing,
  // while LangChain's newer OpenAI responses/custom-tools path returned 400.
  return new ChatOpenAICompletions({
    apiKey: config.apiKey,
    model: config.model,
    temperature: 0.3,
    configuration: {
      baseURL: config.baseURL
    },
  })
}

function createTools() {
  const getCurrentTime = tool(
    async ({ timeZone }) => {
      const now = new Date()
      const resolvedTimeZone = timeZone ?? Intl.DateTimeFormat().resolvedOptions().timeZone

      return JSON.stringify({
        iso: now.toISOString(),
        timeZone: resolvedTimeZone,
        localTime: now.toLocaleString("en-US", {
          dateStyle: "full",
          timeStyle: "long",
          timeZone: resolvedTimeZone,
        }),
      })
    },
    {
      name: "get_current_time",
      description: "Get the current date and time.",
      schema: z.object({
        timeZone: z.string().optional().describe("Optional IANA timezone like America/New_York."),
      }),
    },
  )

  const multiplyNumbers = tool(
    async ({ a, b }) => {
      return JSON.stringify({
        a,
        b,
        product: a * b,
      })
    },
    {
      name: "multiply_numbers",
      description: "Multiply two numbers together.",
      schema: z.object({
        a: z.number().describe("The first number."),
        b: z.number().describe("The second number."),
      }),
    },
  )

  return [getCurrentTime, multiplyNumbers]
}

function parseToolArguments(rawArgs) {
  const trimmedArgs = rawArgs.trim()

  if (!trimmedArgs) {
    return {}
  }

  try {
    return JSON.parse(trimmedArgs)
  } catch {
    const normalizedArgs = trimmedArgs
      .replace(/([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)/g, '$1"$2"$3')
      .replace(/'/g, '"')

    return JSON.parse(normalizedArgs)
  }
}

function normalizeToolCallingResponse(response) {
  if (response.tool_calls?.length > 0 || typeof response.content !== "string") {
    return response
  }

  const toolCallMatches = [...response.content.matchAll(/<\|tool_call>(.*?)<tool_call\|>/g)]

  if (toolCallMatches.length === 0) {
    return response
  }

  const toolCalls = toolCallMatches.map((match, index) => {
    const toolCall = match[1].trim()
    const parsedMatch = toolCall.match(/^call:([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*\})$/s)

    if (!parsedMatch) {
      throw new Error(`Unsupported tool call format: ${toolCall}`)
    }

    return {
      id: `call_${index}_${parsedMatch[1]}`,
      name: parsedMatch[1],
      args: parseToolArguments(parsedMatch[2]),
      type: "tool_call",
    }
  })

  return new AIMessage({
    content: "",
    tool_calls: toolCalls,
    additional_kwargs: response.additional_kwargs,
    response_metadata: response.response_metadata,
    id: response.id,
  })
}

function getMessageText(message) {
  if (typeof message.content !== "string") {
    return JSON.stringify(message.content, null, 2)
  }

  return message.content.replace(/<\|channel>[^\n]*\n<channel\|>/g, "").trim()
}

function createAgent() {
  const config = getAgentConfig()
  const tools = createTools()
  const model = createModel().bindTools(tools)

  return new StateGraph(MessagesAnnotation)
    .addNode("agent", async (state) => {
      const response = await model.invoke([
        new SystemMessage([
          "You are a simple LangGraph agent for Nutanix Enterprise AI inferencing.",
          `You are using the provider named ${config.providerName}.`,
          "Keep answers concise.",
        ].join(" ")),
        ...state.messages,
      ])

      return { messages: [normalizeToolCallingResponse(response)] }
    })
    .addNode("tools", new ToolNode(tools))
    .addEdge(START, "agent")
    .addConditionalEdges("agent", toolsCondition, ["tools", END])
    .addEdge("tools", "agent")
    .compile()
}

async function runAgent(userMessage) {
  const agent = createAgent()
  const result = await agent.invoke({
    messages: [new HumanMessage(userMessage)],
  })
  const finalMessage = result.messages[result.messages.length - 1]

  return {
    result,
    output: getMessageText(finalMessage),
  }
}

async function main() {
  const prompt = process.argv.slice(2).join(" ").trim()

  if (!prompt) {
    throw new Error(
      "Pass a prompt to the CLI, for example: npm start -- 'What time is it and what is 12 * 7?'",
    )
  }

  const { output } = await runAgent(prompt)
  process.stdout.write(`${output}\n`)
}

module.exports = {
  createAgent,
  createModel,
  createTools,
  getAgentConfig,
  runAgent,
}

if (require.main === module) {
  main().catch((error) => {
    process.stderr.write(`${error.message}\n`)
    process.exitCode = 1
  })
}
