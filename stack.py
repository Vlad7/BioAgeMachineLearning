stack = []

while(True):


    command = input("Enter command: ")
    command_parts = command.split(' ')

    match command_parts[0]:
        case 'push':
            stack.insert(0, command_parts[1])
        case 'pop':
            if(len(stack)>0):
                element = stack.pop(0)
                print(element)
        case 'clear':
            stack.clear()
        case 'print':
            for x in stack:
                print(x)

