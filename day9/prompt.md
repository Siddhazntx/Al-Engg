I want to make a multi agent system
First i want to make a single agaent system
I will use LLM(groq)

It will have two tools->
1->One is for web search(tavily)
2->other is for calculation(python calculator)

You can find the api keys in env file

There will be one ask_llm function->
it will decide which tool to use and how many times and there will be a max attemp of 5 times after that it will say cant do it now(exhausted)

Then we will convert it to a multi agent system without langgraph

In the multi agent system there will be three ask llm function->
1-> First will be a manager llm which will manage which llm to use and how many times
2-> Second will br ask_search_llm which will have only access for searching
3->Third will be a ask_math_llm which will be used for calculation and have only access for calculation

The role of each ask llm will be given by a system prompt
Manager llm will have also have a notes file where it will keep track of the responses by the helper llm

Finally we will have token ususage in this also, it will show the token usuage
In the end  we will compare both system and see which is using more tokens
For testing prepare a complex query which involves search and calculation(maybe more than once)
If you have doubts you can ask