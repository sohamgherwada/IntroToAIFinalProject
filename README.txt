WHAT THIS IS
This is our final project for Intro to AI. It's a game between a hacker and a defender on a made-up company network. The hacker starts with one computer and tries to work their way over to the company's database. The defender can see the whole network but can't see where the hacker is. All they get are warnings when something suspicious happens, and those warnings aren't always right. Sometimes the hacker slips by without setting one off, and sometimes a warning goes off when nothing is happening. To slow the hacker down, the defender can cut connections between computers. We want to train an AI to play each side and then have them switch roles.

THE NETWORK
The network has one database, three routers, six servers and thirty regular computers. Each computer hooks up to a router, the routers all connect to each other, and the servers hang off the routers. Only two of the servers connect to the database, so those are the ones that really matter. There are also a few shortcut connections straight from regular computers to servers, kind of like shared folders someone forgot to close, and they let the hacker skip the routers.

THE FILES
config.py: Holds all the setup variables to get the environment ready.
network.py Builds the network where each server connects to 1 or 2 random routers and only 2 of the 6 servers connect to the database. It also builds the servers, nodes and temp links.
game.py: Game setup with rounds and ways to reset the game and observe controls what each player is allowed to see and what they arent not.
play.py: testing file to run and understand the behavior or the game.
