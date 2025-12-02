class ClusteringInterface():
    """K-means clustering interface"""
    def __init__(self):
        pass

    # Make as interface in separate module
    def kmeans_clustering_input(self):
        """K-means clustering input method
        """
        # Initialize the clusters_number variable to zero
        clusters_number = 0

        # The loop runs until the clusters_number variable is zero
        while clusters_number == 0:
            # Let's try to execute the code section below
            try:
                clusters_number = int(input("Enter clusters number: "))
                print("Clusters number: ", clusters_number)

            # If we enter a string, it will not be converted to a number in the int() cast function
            # and a ValueError exception will be raised
            except ValueError:
                print("Enter better number!")

        return clusters_number

    # Make as interface in separate module
    def cmeans_clustering_input(self):
        """K-means clustering input method
        """
        # Initialize the clusters_number variable to zero
        clusters_number = 0

        # The loop runs until the clusters_number variable is zero
        while clusters_number == 0:
            # Let's try to execute the code section below
            try:
                clusters_number = int(input("Enter clusters number: "))
                print("Clusters number: ", clusters_number)

            # If we enter a string, it will not be converted to a number in the int() cast function
            # and a ValueError exception will be raised
            except ValueError:
                print("Enter better number!")

        return clusters_number

