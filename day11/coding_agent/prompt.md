We want to create a coding agent that can fix simple bugs.
We will use the Grok LLM for this. Refer to the previous files and use the same approach.

The LLM should have tools that help it solve bugs.
One tool should search files and list the paths of files related to the bug, as determined by the LLM.
We need a search-in-file tool that provides the line numbers related to the bug.
We also need a replace tool that replaces a line with another line.

To test this, I want to test it myself. Prepare a simple .cpp file and add boilerplate code to it. Do not introduce a bug.
I will introduce the bug and test the agent myself.

I want to describe the bug in simple English in the CLI. The LLM and its tools should then fix the bug.
Keep the system simple and do not use LangGraph.
Also, set a maximum retry limit of 3 attempts. If the LLM cannot fix the bug within this limit, print a message stating that it could not solve the bug.

There should be clear print statements indicating which tool was called at each step so that we can understand the complete flow.
After I change the C++ file and run the agent, the agent should ask me to describe my bug. After I provide the bug description, it should begin solving it.

Do not write any test cases for now.
If anything is unclear, ask me.