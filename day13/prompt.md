Create a simple agent system.

There should be one LLM function using Groq.

Read the API keys from my `.env` file and load them using `python-dotenv`.

Maintain the coding structure that we followed in this lecture.

The system should include one tool called `get_order_history`.

Prepare fake data for 5 customers. Each order should contain:
- An order ID in the format `A0001`, `A0002`, and so on
- A customer name
- The items bought in the order
- The price of the order
- A status: `placed`, `out for delivery`, or `delivered`

This is an electronic shop system where users can only place and view orders online.

The user should be able to provide their name or order ID to the LLM. The LLM should decide whether to call `get_order_history`, retrieve the matching order history, and display it to the user.

Write all code in a single file.

Do not write tests or add evaluation, observability, or guardrail features.

Do not try to protect the LLM from prompt injection or unrelated requests, because I want to teach that later.