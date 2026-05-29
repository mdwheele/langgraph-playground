const dotenv = require("dotenv")
const { AIMessage, HumanMessage, SystemMessage } = require("@langchain/core/messages")
const { tool } = require("@langchain/core/tools")
const { ChatOpenAICompletions } = require("@langchain/openai")
const { END, START, MessagesAnnotation, StateGraph } = require("@langchain/langgraph")
const { ToolNode, toolsCondition } = require("@langchain/langgraph/prebuilt")
const { z } = require("zod")

dotenv.config({ quiet: true })

const tools = [
  tool(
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
  ),

  tool(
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
]

const llm = new ChatOpenAICompletions({
  apiKey: process.env.API_KEY,
  model: process.env.MODEL,
  temperature: 0.3,
  configuration: {
    baseURL: process.env.BASE_URL
  },
}).bindTools(tools)

function getMessageText(message) {
  if (typeof message.content !== "string") {
    return JSON.stringify(message.content, null, 2)
  }

  return message.content.replace(/<\|channel>[^\n]*\n<channel\|>/g, "").trim()
}

const agent = new StateGraph(MessagesAnnotation)
  .addNode("agent", async (state) => {
    const response = await llm.invoke([
      new SystemMessage("You are a simple LangGraph agent for Nutanix Enterprise AI inferencing."),
      ...state.messages,
    ])

    return { messages: [response] }
  })
  .addNode("tools", new ToolNode(tools))
  .addEdge(START, "agent")
  .addConditionalEdges("agent", toolsCondition, ["tools", END])
  .addEdge("tools", "agent")
  .compile()

async function main() {
  const prompt = process.argv.slice(2).join(" ").trim()

  if (!prompt) {
    throw new Error(
      "Pass a prompt to the CLI, for example: npm start -- 'What time is it and what is 12 * 7?'",
    )
  }

  const result = await agent.invoke({
    messages: [new HumanMessage(prompt)],
  })

  const lastMessage = result.messages[result.messages.length - 1]

  process.stdout.write(`${getMessageText(lastMessage)}\n`)
}

main().catch((error) => {
  process.stderr.write(`${error.message}\n`)
  process.exitCode = 1
})
