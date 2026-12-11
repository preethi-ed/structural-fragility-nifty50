def calculate_fragility(
        density,
        largest
):

    score=(

        .5*density+

        .5*(largest/10)

    )

    return score