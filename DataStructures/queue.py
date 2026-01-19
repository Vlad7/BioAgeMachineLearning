queue = []

while(True):


    command = input("Enter command: ")
    command_parts = command.split(' ')

    match command_parts[0]:
        case 'push':
            queue.insert(len(queue), command_parts[1])
        case 'pop':
            if(len(queue)>0):
                element = queue.pop(0)
                print(element)
        case 'clear':
            queue.clear()
        case 'print':
            for x in queue:
                print(x)
