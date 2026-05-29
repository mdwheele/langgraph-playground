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

function getMessageText(message) {
  return typeof message.content === "string"
    ? message.content
    : JSON.stringify(message.content, null, 2)
}

function getLatestHumanMessage(messages) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].getType() === "human") {
      return messages[index]
    }
  }

  return null
}

function getToolCallsForPrompt(prompt) {
  const toolCalls = []

  if (/\b(what time is it|current time|time now)\b/i.test(prompt)) {
    toolCalls.push({
      id: "call_get_current_time",
      name: "get_current_time",
      args: {},
      type: "tool_call",
    })
  }

  const multiplicationMatch = prompt.match(/([+-]?\d+(?:\.\d+)?)\s*(?:\*|x)\s*([+-]?\d+(?:\.\d+)?)/i)

  if (multiplicationMatch) {
    toolCalls.push({
      id: "call_multiply_numbers",
      name: "multiply_numbers",
      args: {
        a: Number(multiplicationMatch[1]),
        b: Number(multiplicationMatch[2]),
      },
      type: "tool_call",
    })
  }

  return toolCalls
}

function createAgent() {
  const config = getAgentConfig()
  const tools = createTools()
  const model = createModel()

  return new StateGraph(MessagesAnnotation)
    .addNode("agent", async (state) => {
      const lastMessage = state.messages[state.messages.length - 1]

      if (lastMessage?.getType() === "tool") {
        const latestHumanMessage = getLatestHumanMessage(state.messages)
        const toolResults = state.messages
          .filter((message) => message.getType() === "tool")
          .map((message) => `${message.name}: ${getMessageText(message)}`)
          .join("\n")

        const response = await model.invoke([
          new SystemMessage([
            "You are a simple LangGraph agent for Nutanix Enterprise AI inferencing.",
            `You are using the provider named ${config.providerName}.`,
            "Answer using the provided tool results when they are available.",
            "Keep answers concise.",
          ].join(" ")),
          new HumanMessage([
            `User request: ${latestHumanMessage ? getMessageText(latestHumanMessage) : ""}`,
            `Tool results:\n${toolResults}`,
          ].join("\n\n")),
        ])

        return { messages: [response] }
      }

      const latestHumanMessage = getLatestHumanMessage(state.messages)
      const toolCalls = latestHumanMessage
        ? getToolCallsForPrompt(getMessageText(latestHumanMessage))
        : []

      if (toolCalls.length > 0) {
        return {
          messages: [new AIMessage({ content: "", tool_calls: toolCalls })],
        }
      }

      const response = await model.invoke([
        new SystemMessage([
          "You are a simple LangGraph agent for Nutanix Enterprise AI inferencing.",
          `You are using the provider named ${config.providerName}.`,
          "Keep answers concise.",
        ].join(" ")),
        ...state.messages,
      ])

      return { messages: [response] }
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
    output:
      typeof finalMessage.content === "string"
        ? finalMessage.content
        : JSON.stringify(finalMessage.content, null, 2),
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
  getToolCallsForPrompt,
  getAgentConfig,
  runAgent,
}

if (require.main === module) {
  main().catch((error) => {
    process.stderr.write(`${error.message}\n`)
    process.exitCode = 1
  })
}
